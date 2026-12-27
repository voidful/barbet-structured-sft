# Barbet 1B Structured SFT

用於 ASR 轉寫候選、TTS 文字讀法、OCR 文字候選與翻譯後編修的
**結構化文字任務模型**，共 1,118,799,096 個參數。

[模型](https://huggingface.co/OpenFormosa/barbet-1b-structured-sft) · [說明網站](https://voidful.github.io/barbet-structured-sft/zh.html) ·
[English](README.md) · [實際預測](docs/examples.md)

## 目前能做什麼

在提供參照文字、完整任務契約與指定輸出格式時，可以執行候選修正、
證據標記與判定。固定合成測試 408 題皆能解析，整份答案完全相符
214/408（52.45%）；判定與證據清單各為 408/408。

**自由形式指令仍弱。** 另外 16 題新指令皆未答對；程式碼及數學的
BPB（越低越好）分別退步 27.36%、16.21%。這次只訓練文字，沒有直接
處理音訊、影像像素或產生語音波形。1M 是設定上限，並非本版重新驗證的能力。

## 先預覽自己的文字

這一步只需 Python 3.9 以上版本。`--ocr-pair` 的第一個參數是清晰參照，第二個是 OCR 辨識結果。以下把訂單編號的數字 0 誤讀成英文字母 O。多個對齊區塊可以重複傳入 `--ocr-pair`。

```bash
python scripts/infer.py --list-examples
python scripts/infer.py --ocr-pair '訂單編號 TW-0193' '訂單編號 TW-O193' --inspect-ocr
python scripts/infer.py --ocr-pair '訂單編號 TW-0193' '訂單編號 TW-O193' --preview
python scripts/infer.py --example ocr_correction --preview > request.json
python scripts/infer.py --messages request.json --preview
```

用 `--inspect-ocr` 在窄螢幕逐段對照清晰參照（REF）和辨識文字（OCR）。每一段列出證據編號，`changed` 表示文字有差異，`same` 表示相同。引號與換行會轉義，內容會出現在畫面上。要儲存模型實際輸入時請用 `--preview`。兩種模式皆可離線使用。

手改 OCR 請求時，每個證據編號必須唯一、每段文字都要有內容，參照與辨識結果的段數也要相同。程式依照順序配對，仍需自行確認每對指的是同一段。

`--preview` 只列出實際訊息及生成長度上限的 JSON，不需下載權重或安裝模型套件。畫面會顯示完整輸入，請避免在共享終端輸入敏感內容，重導輸出請用新檔名。範例最外層的 `reference` 解答不會送入模型，但結構化訊息本身**含有清晰參照**，且指定要修正已知錯誤，不能用來判斷一份未知文件是否有錯。其他任務可參照對應範例用 `--messages` 載入。移除 `--preview` 才會載入模型、檢查實際 token 長度並推論。執行 `python -m unittest discover -s tests` 可離線檢查八個範例。

## 開始使用

```bash
git clone https://github.com/voidful/barbet-structured-sft.git
cd barbet-structured-sft
python -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.11.0 packaging ninja setuptools wheel
python -m pip install --no-build-isolation -r requirements-inference.txt
python scripts/infer.py --example ocr_correction --device cuda:0
```

已測環境為 Python 3.12、PyTorch 2.11.0、CUDA 13.0 與 H200。
Mamba 與 causal-conv1d 需要相容的 CUDA 建置環境。載入器會保留
336 個 FP32 Mamba 參數，其餘權重為 BF16；不要對整個模型呼叫
`.half()` 或 `.bfloat16()`。短輸入可使用 `--device cpu`。

## 檢查一次 OCR 修正

安裝後以剛才保存的 `request.json` 試跑短輸入。推論指令保留原始預測，即使生成被截斷或格式錯誤，也會輸出結果並在標準錯誤顯示警告。

```bash
python scripts/infer.py --messages request.json --device cpu --output result.json
python scripts/infer.py --messages request.json --check-ocr-result result.json
```

第二行只需標準函式庫。檢查範圍是兩份對齊文字之間一個已知的區塊差異，會比對替換動作、證據識別碼與完整文字。通過回傳 0，失敗回傳 1。未檢查信心值或其他任務。遇到截斷時請檢查 `limit_reached` 和模型輸出，增加長度上限也不保證一定能產生有效 JSON。

## 訓練與公開證據

- 完整 980,000 筆 train 資料、1 epoch、7,657 步。
- 1,490,165,039 個輸入 tokens，225,601,357 個答案／EOS tokens 參與 loss。
- 不截斷、不跨樣本 packing；最長樣本 168,442 tokens。
- 所有匯出權重逐張量核對通過。此次公開發布沿用 2026-09-16 的權重，沒有再訓練。
- 原始 base 是獨立的存取受限倉庫；舊的 6,955 筆保留測試語料未公開。
  公開腳本與完整原始重訓所需的可取得資源，分別記載於[重現文件](docs/reproducing.md)。

## 文件

[使用方法](docs/usage.md) · [評估與限制](docs/evaluation.md) ·
[範例](docs/examples.md) · [架構](docs/architecture.md) ·
[貢獻方式](CONTRIBUTING.md) · [引用](CITATION.cff)

**Apache-2.0 授權。** 本專案程式碼、發布的 SFT 權重、文件與隨附範例
採用 Apache License 2.0；第三方元件及另行發布的完整訓練資料集保留各自條款。
詳見 [LICENSE](LICENSE)、[NOTICE.md](NOTICE.md) 與[授權說明](docs/licensing.md)。
