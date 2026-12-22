# R4 検証版の運転手順

新しい短いパスに展開する。既存の個体、鍵、データベース、モデル設定とは混在させない。R3以前の文書は履歴。35B単独用の手順を以下に示す。初回の独立管理者による許可、署名、アクセス権設定が必要。サンプルには鍵、既定課題、採用予定の能力を含めていない。

## 1 学習側

Windowsで展開先を作業ディレクトリにする。既存のUbuntuのキャッシュと仮想環境を使う。モデルサーバーがすでに同じ構成で稼働中なら起動を省く。

    wsl.exe -d Ubuntu --exec bash ./Start-LAMQ-Offline.sh

別のPowerShellで次を実行する。Setupは新規展開先のWindows用依存関係を準備する。LAMQをインストールする処理はない。

    Invoke-RestMethod http://127.0.0.1:8000/v1/models
    .\work\EVA\Setup-Daily.ps1
    Copy-Item local-lamq.example.json local-run.json

qwen4-35b-a3bを確認。8192枠、最大6144出力。daily-models.jsonを置かない。公開資料アクセスは許可済みの提供元だけを選ぶ。例は1200秒×36周期、各停止時に最大300秒の評価待ち。長時間の監視にCodexは不要。

## 2 独立管理者による初期設定

学習側から変更できない同一版の別コピーを使用する。別のWindowsアカウントとその管理下の専用WSL2を使用する。Windows側にはDaily依存関係とpywin32が必要。UbuntuのLinuxファイルシステム上の /opt/eva に検証済み展開物、/opt/eva-venv にPython 3.12とEVA依存関係を置き、root所有、一般書込不可にする。/etc/eva-station/authority.pub は独立許可者のEd25519公開鍵32バイト。学習側に管理者権限、評価用WSLアクセス、秘密鍵を付与しない。

専用の非root評価者に未作成の専用領域を作成する権限を安全に委任した上で、次を一度だけ実行する。ISSUER_HEXは独立発行者の公開鍵64桁。既に存在する領域は再使用しない。

    umask 077
    /opt/eva-venv/bin/python -I -B /opt/eva/evaluator/birth.py /var/lib/eva-station "$ISSUER_HEX"

空の初期状態と審査側の同一世代を生成する。学習側へ渡すのは initial.zip、owner、parent、sha256 と必要な公開鍵のみ。評価者専用領域は0700、秘密ファイルは0600。authority.pubの同一コピー、review.bin、issuer.bin、verdict.bin（各32バイトの相異なる秘密鍵）、grant.jsonを独立管理者が配備する。テスト用鍵を転用しない。

grant.jsonはscopeとsignatureを持つ。署名はstation.AUTHとstation.encode(scope)の連結に対する許可者の署名を16進表記する。scopeの形式はeva-standing-review/1。owner、parent、review、issuer、verdict、issued、expires、learner_uid、evaluator_uid、operator_sid、learner_sid、baseline、descendants、policies、independent_nonexposure、allow_review_and_reservation、allow_stopped_captureを独立側で決定する。UIDとSIDは実際の別主体に対応させる。descendantsは許可する世代遷移数で上限128。期限は実験期間を考慮する。

records内の方針はfileとsha256で固定する。eva-generated-domain/1ではreference、operations、approved_sources、context、basis、metric、generation、scope、exposure_inventory、banksを指定する。書式はqa/test_station.pyのsetupとevaluator/station.pyを参照。訓練、未見、再現、対照用のtraining、holdout、replay、comparisonは独立したorigin、split、秘密の乱数seedを持つ別ファイルとして固定する。参照規則はwork/operator/daily_material_author.pyのREFERENCESに限定する。実験対象や期待結果を学習側から受け取って許可書を作らない。方針に含まれない操作や出典は保留になる。

## 3 接続と再開

学習側の展開先直下にinitial.zipを配置。local-run.jsonのowner、parent、initial_sha256、training_pin（issuer）、verdict_pinを実値に置換する。

    .\Start-35B.cmd --prepare

表示されたgrowth-で始まる新規パスを独立側broker.example.jsonのrunに反映し、broker.jsonとして保存する。authority、両SID、所有者、公開鍵、distroとlinux_userを実値にする。独立側は実行先を読み取れ、停止ロックを取得し、window-result.json、training、verdictsへ書き込める必要がある。学習側から独立側への書き込みは許可しない。独立側のWindowsと専用Ubuntuでそれぞれ次を起動する。

    .\work\EVA\.venv\Scripts\python.exe -I -B evaluator/window.py broker.json
    /opt/eva-venv/bin/python -I -B /opt/eva/evaluator/contrast.py --watch

学習側は次のID部分を置換して実行する。

    .\Start-35B.cmd --resume growth-ID

停止は対象のgrowthフォルダにSTOPを置く。停止を確認し、再開時には自分で置いたSTOPを外して同じ設定とIDで再実行する。実行中マーカーやロックの強制解除は禁止。events.jsonl、process.log、progress.jsonと独立側のevents.jsonl、ledger.sqliteのcontrastsを分離保管する。最終周期は採用同期のみ。同期の時間切れは再開待ち。finishedは予定周期の終了を表し、合格を意味しない。未評価の新規要求や採用待ちを残す場合がある。
