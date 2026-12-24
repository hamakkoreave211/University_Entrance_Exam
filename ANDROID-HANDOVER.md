# 大学受験マスター Android化 1.0.0（初回候補）
- 正式HTML Library 第20版（SHA-256 f18236dc48583ede2b200fe6bc6c051ebeddb0f5052431db1a53799328fd2c7e）。公開mainのindexは末尾改行1つのみ差異。
- Androidは専用ID jp.nekoasuka.universityexam。既存家計簿・就職アプリから独立。旧ブラウザのIndexedDBは別領域なので、旧環境の最新JSONを保存し、新アプリに明示的に取り込む。取り込み・照合前に旧環境を消去しない。
- WebViewAssetLoaderで同梱HTMLを提供。Android専用生成時のみネイティブ連携スクリプトを追加しSW登録を停止。HTML既存のDB名・保存キー・問題、回答、採点、進捗の仕様は維持。アイコンは既存公開版を利用。
- カメラ（映像のみ）、ファイル選択、SAF保存、PNG/文字クリップボードのネイティブ連携。許可済OCRのCDN経路のみアプリ内外部通信を許可。ChatGPT等は外部のアプリ・ブラウザへ移動。バックアップ、秘密鍵、端末データはリポジトリに送らない。
- 手元のテストは元HTML同一性、JS構文、模擬クリップボード・PNG保存。実機の撮影、OCR、採点連携、JSON復元、起動時間は未確認。保存上限32MiBは初回候補の安全上限。
- GitHub Actionsで unsigned release をビルド。専用鍵による正式署名は本人確認後に実施。Android版のGitブランチは university-android-v100。公開mainに変更を加えない。
