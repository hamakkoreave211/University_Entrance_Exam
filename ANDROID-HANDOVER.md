# 大学受験マスター Android化 1.0.0（初回候補）
- 正式HTML Library 第20版（SHA-256 f18236dc48583ede2b200fe6bc6c051ebeddb0f5052431db1a53799328fd2c7e）。公開mainのindexは末尾改行1つのみ差異。
- Androidは専用ID jp.nekoasuka.universityexam。既存家計簿・就職アプリから独立。旧ブラウザのIndexedDBは別領域なので、旧環境の最新JSONを保存し、新アプリに明示的に取り込む。取り込み・照合前に旧環境を消去しない。
- WebViewAssetLoaderで同梱HTMLを提供。Android専用生成時のみネイティブ連携スクリプトを追加しSW登録を停止。HTML既存のDB名・保存キー・問題、回答、採点、進捗の仕様は維持。アイコンは既存公開版を利用。
- カメラ（映像のみ）、ファイル選択、SAF保存、PNG/文字クリップボードのネイティブ連携。許可済OCRのCDN経路のみアプリ内外部通信を許可。ChatGPT等は外部のアプリ・ブラウザへ移動。バックアップ、秘密鍵、端末データはリポジトリに送らない。
- 手元のテストは元HTML同一性、JS構文、模擬クリップボード・PNG保存。実機の撮影、OCR、採点連携、JSON復元、起動時間は未確認。保存上限32MiBは初回候補の安全上限。
- GitHub Actionsで unsigned release をビルド。専用鍵による正式署名は本人確認後に実施。Android版のGitブランチは university-android-v100。公開mainに変更を加えない。

## 1.0.1 PP-OCRv6 small 開発候補（2026-12-25）
- 本版はソース候補。既存の正式APK・HTML・保存データへの適用、正式署名はまだ行っていない。
- PaddleOCR v3.7.0 の公式Android SDK（ONNX Runtime / OpenCV）を共通のKotlinブリッジで使用する。画像は端末内で処理し、認識結果は本人による確認後に登録。公式推論モデル本体は取得済み・SHA-256一致確認済み。ビルド時に同じ配布元から取得するか、共通モデルZIPを展開して環境変数 PPOCR_MODELS_DIR に models フォルダを指定すると、検証済みファイルを利用可能。APKへ同梱する予定。推論時にはダウンロードしない。
- 取得先・バージョン：`tools/prepare_ppocr.py` に固定。small検出・認識ONNXのSHA-256を検証し、不足・不一致時はビルドを停止する。
- 既存DB・保存キー・アプリIDは変更していない。原画像やバックアップ、秘密鍵、端末データはソース候補に同梱しない。
- 開発環境：JDK 17 + Android SDK 35 + Gradle 8.9。公式SDK・モデルのダウンロードが必要。初回ビルド：`python3 tools/prepare_ppocr.py`。
- 続いて python3 tools/prepare_exam_assets.py を実行し、gradle :app:assembleRelease。教材・採点画像の両経路で新OCRを選択する。元のブラウザ版HTMLは変更なし。
- 旧OCRの代替エンジンへの自動切替なし。OCRの失敗時は原画像照合・手入力を継続可能。
- 検証済み：JavaScript構文・共通ブリッジの模擬応答・採点候補の曖昧性判定・データ保持の静的比較。公式ONNX実モデルをPCで実行し、生成テスト画像4例（採点結果、85/100点、数学、SPI TEST）の認識完全一致と検出マップの非空を確認。Androidアプリの実動作試験とは別。
- 未検証：公式モデルを含むAARの実ビルド、Androidコンパイル、署名、実機OCR精度・速度・メモリ・全画面操作。
- 言語構成：Java/JavaScript/HTML/CSS/Python + Kotlin、公式SDK内のC/C++系ネイティブ推論処理。独自Rust処理は今回未追加（本処理に必要な範囲に限定）。
