# Code-Bot

Python 3.11 と Git が必要です。GPUは使いません。
Windows(PowerShell)の手順です。macOS / Linux では `py -3.11` を `python3.11` に、`.venv\Scripts\python` を `.venv/bin/python` に読み替えてください。

## 1. 準備

```powershell
git clone https://github.com/horikoshi913/Code-Bot.git
cd Code-Bot
py -3.11 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python setup_data.py
.venv\Scripts\python -m pytest -q
```

`setup_data.py` は、教科書の公式リポジトリと配布モデル(約130MB)を取得します。

## 2. 課題1: モデル比較

```powershell
.venv\Scripts\python eval_task1.py
.venv\Scripts\python check_results.py task1
```

## 3. 課題2: GRPOの汎化

```powershell
.venv\Scripts\python run_task2.py
.venv\Scripts\python eval_task2.py
.venv\Scripts\python analyze_task2.py
.venv\Scripts\python check_results.py task2
```

`run_task2.py` は SFT と GRPO を3回ずつ学習します(Ryzen 7 5800U で合計約70分)。中断しても、もう一度実行すれば終わった分は飛ばします。

## 4. 図の作成(課題1と2の後)

```powershell
.venv\Scripts\python figures.py
```

結果は `results/` に保存されます。`check_results.py` は、元の実験の結果(`expected/`)と比べます。
