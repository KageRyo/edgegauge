# EdgeGauge

[![CI](https://github.com/KageRyo/edgegauge/actions/workflows/ci.yml/badge.svg)](https://github.com/KageRyo/edgegauge/actions/workflows/ci.yml)

新版模型在**你的裝置**上真的比較快嗎？快多少？

EdgeGauge 在你自己的硬體上量測 ONNX 模型、保存每一次結果，並告訴你改版後有沒有變慢。可以比較模型版本、執行環境（ONNX Runtime 的 CPU 與 CUDA、TensorRT）和 batch size，用網頁、命令列，或直接放進 CI 檢查。支援 Linux 和 Windows，從裝了顯示卡的 PC 到 Jetson Nano 都能用。

[English](README.md)

![32 位元與 8 位元模型的比較頁，包含判定、各項指標與每一輪的數值](docs/images/compare.png)

## 快速開始

需要先安裝 [uv](https://docs.astral.sh/uv/)，沒有 Python 時它會一併安裝。

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv sync --extra cpu
$ uv run --no-sync python examples/fetch_models.py
```

最後一行會下載三個公開模型（Apache-2.0，共 17 MB）並核對 SHA-256。沒有網路時，可以用 `examples/make_models.py` 產生兩個小模型。

| 硬體 | 安裝指令 |
|---|---|
| CPU | `uv sync --extra cpu` |
| NVIDIA GPU | `uv sync --extra gpu` |
| NVIDIA GPU 加 TensorRT（限 Linux） | `uv sync --extra gpu --extra tensorrt`（多 4 GB） |
| Jetson Nano，JetPack 4.6 | [Jetson 安裝說明](docs/jetson.md) |

### 網頁介面

```console
$ uv run --no-sync edgegauge serve
```

開啟 <http://127.0.0.1:8765>，加入 `data/models/mobilenetv2-12.onnx`，選擇後端並開始量測。對 `mobilenetv2-12-int8.onnx` 做同樣的事，再到 Runs 頁勾選兩筆結果，就能比較。

也可以改用 Docker：

```console
$ docker compose up --build                                          # CPU
$ docker compose -f compose.yaml -f compose.gpu.yaml up --build      # NVIDIA GPU
```

### 命令列

```console
$ uv run --no-sync edgegauge models add data/models/mobilenetv2-12.onnx --name mobilenetv2 --version fp32
$ uv run --no-sync edgegauge models add data/models/mobilenetv2-12-int8.onnx --name mobilenetv2 --version int8
$ uv run --no-sync edgegauge run mobilenetv2:fp32
$ uv run --no-sync edgegauge run mobilenetv2:int8
$ uv run --no-sync edgegauge runs list
$ uv run --no-sync edgegauge compare 基準的編號 新版的編號
```

命令列和網頁共用同一份資料。[所有指令](docs/usage.md)

## 模型變慢時讓 CI 失敗

`gate` 在同一台機器上輪流量測兩個模型檔。第二個模型變慢的幅度超過門檻時，結束碼是 1。不同次的 CI 之間不需要保存任何資料。

```console
$ uvx --from "edgegauge[cpu] @ git+https://github.com/KageRyo/edgegauge@v0.1.0" \
    edgegauge gate released.onnx candidate.onnx
```

以 8 位元的 MobileNetV2 當舊版、32 位元的當新版，會印出：

```text
┏━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━━━┳━━━━━━━━━━━┳━━━━━━━━━┳━━━━━━━┳━━━━━━━━━━━━┓
┃ Metric               ┃ Baseline ┃ Candidate ┃  Change ┃ Limit ┃ Result     ┃
┡━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━━━╇━━━━━━━━━━━╇━━━━━━━━━╇━━━━━━━╇━━━━━━━━━━━━┩
│ Inference p50 (ms)   │     1.20 │      2.14 │  +78.7% │   10% │ regression │
│ Inference p95 (ms)   │     1.64 │      2.93 │  +78.3% │   20% │ regression │
│ Inference p99 (ms)   │     2.42 │      3.65 │  +51.0% │       │            │
│ End-to-end p50 (ms)  │     1.40 │      2.41 │  +72.8% │       │            │
│ Throughput (items/s) │   794.58 │    446.86 │  -43.8% │   10% │ regression │
│ Model load (ms)      │    24.22 │     90.80 │ +274.8% │       │            │
│ Peak memory (MB)     │   103.37 │    126.52 │  +22.4% │       │            │
└──────────────────────┴──────────┴───────────┴─────────┴───────┴────────────┘
Regression: slower than the limits allow.
```

[門檻、結束碼與 GitHub Actions 範例](docs/usage.md#gate-a-model-in-ci)

## 功能

- **先檢查模型再使用。** 記錄名稱、版本、SHA-256、輸入與輸出，並在每個後端實際推論一次。檔案損壞、使用自訂算子或引用其他檔案的模型會被拒絕。
- **分開量不同的時間：** 建立 TensorRT engine、載入、首次推論、推論、端到端，並提供 p50、p95、p99、吞吐量、錯誤率，以及 CPU、記憶體和 GPU 用量；硬體有感測器時，也記錄溫度、時脈和功耗。
- **看得出模型實際在哪裡執行。** ONNX Runtime 顯示使用 CUDA 時，大部分算子可能仍在 CPU 上；GPU 無法啟動時，它也會自己改用 CPU。前者會逐一列出算子，後者會直接判為不可用。
- **確認 GPU 算得對。** 每次在 GPU 上量測前，都先拿一筆結果和 CPU 比對，差太多就會警告。
- **謹慎判斷退步。** 變慢的幅度要超過門檻，而且每一輪都變慢，才算退步。各輪結果不一致時會顯示「還不清楚」；工作內容或機器不同時不下判定。
- **可以重現。** 設定、環境、輸入資料的雜湊值和每一筆樣本都會保存，也能匯出。`edgegauge reproduce` 可以在另一台機器重跑匯出的測試。
- **不會失控。** 每一輪都是獨立程序，有時間與記憶體上限。測試依序執行，可以取消，重新啟動後佇列還在。

![Jetson Nano 上的一次測試：延遲表、建立 engine、載入、首次推論、資源用量，以及所有樣本的分布](docs/images/run.png)

## 運作方式

```mermaid
flowchart LR
    web["網頁介面<br/>與 HTTP API"] --> service["核心服務<br/>檢查、佇列、判定"]
    cli["命令列"] --> service
    service --> db[("SQLite<br/>模型、測試、樣本")]
    service --> worker["工作程序<br/>每一輪都是新的"]
    worker --> ort["ONNX Runtime<br/>CPU, CUDA"]
    worker --> trt["TensorRT"]
```

伺服器和命令列共用同一套核心服務和資料庫。只有工作程序會載入模型，而且一次只跑一個測試，所以模型當掉或吃光記憶體時，只會影響那一次測試。每一輪依序量測載入、首次推論、暖機、推論，以及包含編碼與解碼的端到端時間。使用 TensorRT 時，engine 在第一輪之前建立一次，時間另外計算。

[架構與設計取捨](docs/architecture.md)、[量測方法](docs/methodology.md)（英文）

## 實測結果

MobileNetV2，每次推論一張影像。表中是單次推論時間的中位數（p50），不含建立 engine 和載入模型。兩台機器用同一份模型檔和同一份輸入資料，各跑 5 輪、每輪 500 次。

**桌機：** Intel Core i7-12700KF、NVIDIA RTX 3090、ONNX Runtime 1.32、TensorRT 11.5

| 權重 | CPU | CUDA | TensorRT |
|---|---:|---:|---:|
| 32 位元 | 2.05 ms | 1.30 ms | 0.62 ms |
| 16 位元 | | 1.24 ms | 0.62 ms |
| 8 位元，QOperator 格式 | 1.17 ms | 1.58 ms，68 個節點有 65 個在 CPU | 不接受 |
| 8 位元，QDQ 格式 | 5.15 ms | 3.60 ms | 0.60 ms |

**Jetson Nano 2 GB：** 4 核 Cortex-A57、Maxwell GPU、JetPack 4.6.1、功耗模式 MAXN、ONNX Runtime 1.28、TensorRT 8.2

| 權重 | CPU | TensorRT | CUDA，另一支腳本 ¹ |
|---|---:|---:|---:|
| 32 位元 | 42.9 ms | 14.2 ms | 24.6 ms |
| 16 位元 | | 14.0 ms | 22.6 ms |
| 8 位元，QOperator 格式 | 20.9 ms | 不接受 | 40.7 ms，76 個節點有 71 個在 CPU |
| 8 位元，QDQ 格式 | 43.3 ms | 這顆 GPU 不支援 8 位元 | 356 ms |

¹ 新版 ONNX Runtime 沒有給這塊板子的 CUDA 版本，所以 CUDA 在這裡不是 EdgeGauge 的後端。數字來自 [`ort_cuda.py`](scripts/jetson/ort_cuda.py)，它用 ONNX Runtime 1.10 重做同樣的量測流程（QDQ 模型每輪 100 次）。

**第一次拿到結果之前**，程式還要等下面這些步驟。以 32 位元模型為例：

| 機器 | 後端 | 建立 engine（一次） | 載入 | 首次推論 | 之後每次推論 |
|---|---|---:|---:|---:|---:|
| 桌機 | CPU | | 50 ms | 4.1 ms | 2.05 ms |
| 桌機 | CUDA | | 293 ms | 255 ms | 1.30 ms |
| 桌機 | TensorRT | 27.6 秒 | 135 ms | 2.1 ms | 0.62 ms |
| Jetson Nano | CPU | | 95 ms | 56 ms | 42.9 ms |
| Jetson Nano | TensorRT | 74.3 秒 | 10.6 秒 | 7.6 秒 | 14.2 ms |

- **8 位元模型「跑在 CUDA 上」可能比 CPU 還慢。** ONNX Runtime 的 CUDA 沒有 QOperator 格式那些算子，所以模型大部分留在 CPU。EdgeGauge 在量測前就會顯示：

![8 位元模型頁：選擇 CUDA 時，68 個節點有 65 個留在 CPU](docs/images/model.png)

- **跑得快，結果也可能是錯的。** Jetson 上的 TensorRT 8.2 接受 16 位元模型，速度正常，輸出卻是錯的。EdgeGauge 已經避開這個問題，並且在每次 GPU 量測前，先拿一筆結果和 CPU 比對。

[完整結果](docs/results.md)另有 p95、p99、吞吐量、記憶體、溫度、功耗、不同 batch size、多個客戶端，以及重複量測的差異。[原始資料](results)包含每一筆樣本。

## 和其他工具的差別

現有工具各自解決一部分問題：

| 工具 | 擅長 | 還要自己處理的事 |
|---|---|---|
| [`onnxruntime_perf_test`](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/test/perftest) | 用 ONNX Runtime 量單一模型 | 保存結果、比較、判斷差異是不是真的 |
| [MLPerf Inference](https://github.com/mlcommons/inference) | 任務與情境固定、經過審查的正式成績 | 開發過程中快速檢查自己的模型 |
| [Triton Perf Analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/cli.html) | 對模型伺服器做負載測試 | 直接在程式裡執行、沒有伺服器的模型 |
| [Bencher](https://github.com/bencherdev/bencher) | 長期追蹤任何效能數字 | 和模型有關的一切：輸入、裝置、暖機 |

EdgeGauge 把推論交給 ONNX Runtime 和 TensorRT，自己負責模型登錄、可重現的量測、保存原始樣本，以及一個可以追問理由的判定。

## 文件（英文）

- [命令列、CI 與 API](docs/usage.md)
- [量測方法](docs/methodology.md)，以及怎樣才算退步
- [架構](docs/architecture.md)、設計取捨、安全性，以及如何加入新的後端
- [在 Jetson 上使用](docs/jetson.md)
- [完整實測結果](docs/results.md)，附[原始資料](results)和重跑用的腳本

## 限制

- 只量速度與記憶體，**不量準確度**。
- 後端目前有 ONNX Runtime 的 CPU 和 CUDA，以及 TensorRT；OpenVINO 等[尚未實作](docs/architecture.md#add-a-backend)。
- TensorRT 只支援輸出大小固定的模型，而且容器裡沒有附 TensorRT。
- 輸入是隨機產生的，還不能上傳自己的樣本。
- 模型必須是單一檔案，輸入必須是張量。外部權重、文字輸入、sequence 和 map 會被拒絕。
- 給一個人在一台機器上使用，沒有登入功能，請不要開放到網路上。
- GPU 使用率與記憶體是整張卡的數值。

已在 WSL2（Python 3.11 與 3.13）、Windows 11 原生環境（CPU）、CPU 與 GPU 容器，以及 Jetson Nano 2 GB（JetPack 4.6.1）實機上測試。TensorRT 測過 8.2.1、10.16 和 11.5 三個版本。較新的 Jetson 還沒有測過。

## 授權

[MIT](LICENSE)。內附檔案沿用各自的授權：[Preact 與 htm](src/edgegauge/web/vendor/htm-preact.LICENSE)、[B612 字型](src/edgegauge/web/vendor/b612.LICENSE)。
