"""Bounded synchronous operand handoff while local source authority is current."""
from dataclasses import dataclass
import asyncio
import os


@dataclass(frozen=True)
class TransactionalInput:
    """Trusted host-only authority check and the DB transaction that protects it."""
    check: object
    transaction: object

    def __call__(self):
        return self.check()


def bound_source(check, transaction):
    if check is None or isinstance(check, TransactionalInput):
        return check
    return TransactionalInput(check, transaction)


def _while_current(check, send):
    if isinstance(check, TransactionalInput):
        # A single short synchronous write: never wait for pipe capacity
        # with this SQLite writer lock held.
        with check.transaction():
            check()
            return send()
    check()
    return send()


def _pipe_write(fd, data):
    """One actual nonblocking POSIX pipe write, not a deferred stream feed."""
    return os.write(fd, data)


async def send_guarded(process, raw, check):
    """Check each actual Linux write; never enqueue CPython communicate(raw).

    Windows does not expose the same nonblocking fd contract. Preserve the
    supported transport with one small admitted chunk before each flush; no
    Windows physical delivery timing guarantee is inferred here.
    """
    stream = process.stdin
    data = memoryview(raw)
    stride = 4096
    if os.name == "posix":
        pipe = stream.transport.get_extra_info("pipe")
        fd = -1 if pipe is None else pipe.fileno()
        if fd < 0 or os.get_blocking(fd):
            stream.close()
            raise RuntimeError("guarded_local_pipe_not_nonblocking")
        try:
            while data:
                try:
                    sent = _while_current(check, lambda: _pipe_write(fd, data[:stride]))
                    if sent <= 0:
                        raise BrokenPipeError
                    data = data[sent:]
                except BlockingIOError:
                    await asyncio.sleep(.001)
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            stream.close()
        return
    await _send_buffered_transport(stream, data, check, stride)


async def _send_buffered_transport(stream, data, check, stride=4096):
    """No transport close/flush on an unsuccessful or cancelled guarded send."""
    try:
        while data:
            block = data[:stride]
            _while_current(check, lambda: stream.write(block))
            data = data[len(block):]
            # Keep no more than one admitted block pending in the transport.
            while stream.transport.get_write_buffer_size():
                check()
                await asyncio.sleep(.001)
            await stream.drain()
        check()
    except (BrokenPipeError, ConnectionResetError):
        stream.transport.abort()
    except BaseException:
        # close() can flush buffered bytes. Refusal, failed I/O and
        # cancellation must instead drop anything not handed to the child.
        stream.transport.abort()
        raise
    else:
        stream.close()
