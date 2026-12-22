import hashlib
import unittest

from eva.kernel import canonical
from matched_research_projection import DOMAIN, METRIC
from wsl_cold_entry import _C_FORMAT, _checked_c_capsule, _research_main


class Receiver(unittest.TestCase):
    def packet(self):
        uid="aaaaaaaa-bbbb-4ccc-8ddd-eeeeeeeeeeee"
        anchor={name:"1"*64 for name in (
            "request_sha256","original_install_sha256","before_genome",
            "after_database_sha256","method","task_scope","experience")}
        anchor.update(owner=uid,event=uid,candidate=uid,after_genome="2"*64,
                      before_epoch=1,after_epoch=2,session="cognition-session:"+"3"*64)
        return {"format":_C_FORMAT,"anchor":anchor,
                "view":{"kind":"matched_research_comparison","scope":DOMAIN,"metric":METRIC,
                        "status":"matched_blind_tie","adoption_allowed":False,
                        "task_choice_compared":False,"cpu_rss_matched":False}}

    def decode(self, packet):
        raw=canonical(packet).encode()
        return _checked_c_capsule(raw,hashlib.sha256(raw).hexdigest())

    def test_only_expected_public_shape(self):
        packet=self.packet()
        anchor,view=self.decode(packet)
        self.assertEqual(anchor.request_sha256,packet["anchor"]["request_sha256"])
        self.assertEqual(view,packet["view"])
        for extra in ("labels","inputs","prompts","credential","key","filename"):
            bad=self.packet()
            bad["view"][extra]="private"
            with self.assertRaisesRegex(PermissionError,"capsule_invalid"):
                self.decode(bad)

    def test_digest_and_canonical_pin(self):
        raw=canonical(self.packet()).encode()
        with self.assertRaisesRegex(PermissionError,"capsule_unbound"):
            _checked_c_capsule(raw,"f"*64)
        raw+=b" "
        with self.assertRaisesRegex(PermissionError,"capsule_invalid"):
            _checked_c_capsule(raw,hashlib.sha256(raw).hexdigest())

    def test_bad_lineage_or_promotion_refuses(self):
        packet=self.packet()
        packet["view"]["adoption_allowed"]=True
        with self.assertRaisesRegex(PermissionError,"capsule_invalid"):
            self.decode(packet)
        packet=self.packet()
        packet["anchor"]["after_epoch"]+=1
        with self.assertRaisesRegex(PermissionError,"invalid_research_anchor"):
            self.decode(packet)

    def test_distinct_positional_mode_requires_capsule_digest_arg(self):
        with self.assertRaisesRegex(PermissionError,"bad_cold_research_args"):
            _research_main(["research-c","pin","a-sha","30","19","20","21"])
        with self.assertRaisesRegex(PermissionError,"bad_cold_research_args"):
            _research_main(["research","pin","a-sha","30","c-sha","19","20","21"])
