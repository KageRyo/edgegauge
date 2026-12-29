# EdgeGauge

新版模型在**你的裝置**上真的比較快嗎？快多少？

EdgeGauge 可以登錄 ONNX 模型、用可重現的設定量測推論效能，並比較不同版本、CPU 與 GPU，或不同 batch size。它在自己的電腦上執行，提供網頁介面、HTTP API 和命令列；模型變慢時，命令列可以讓 CI 失敗。

[English](README.md)

![32 位元與 8 位元模型的比較頁，包含判定、各項指標與每一輪的數值](docs/images/compare.png)

## 為什麼要再做一個

現有工具各自解決一部分問題：

| 工具 | 擅長 | 還要自己處理的事 |
|---|---|---|
| [`onnxruntime_perf_test`](https://github.com/microsoft/onnxruntime/tree/main/onnxruntime/test/perftest) | 用 ONNX Runtime 量單一模型 | 保存結果、比較、判斷差異是不是真的 |
| [MLPerf Inference](https://github.com/mlcommons/inference) | 任務與情境固定、經過審查的正式成績 | 開發過程中快速檢查自己的模型 |
| [Triton Perf Analyzer](https://docs.nvidia.com/deeplearning/triton-inference-server/user-guide/docs/perf_analyzer/docs/cli.html) | 對模型伺服器做負載測試 | 直接在程式裡執行、沒有伺服器的模型 |
| [Bencher](https://github.com/bencherdev/bencher) | 長期追蹤任何效能數字 | 和模型有關的一切：輸入、裝置、暖機 |

EdgeGauge 補的是中間這一段。推論交給 ONNX Runtime，它負責模型登錄、可重現的量測、保存原始樣本，以及一個可以追問理由的判定。

## 快速開始

需要先安裝 [uv](https://docs.astral.sh/uv/)，沒有 Python 時它會一併安裝。

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv sync --extra cpu            # 有 NVIDIA GPU 時改用 --extra gpu
$ uv run --no-sync python examples/fetch_models.py
$ uv run --no-sync edgegauge serve
```

開啟 <http://127.0.0.1:8765>，加入 `data/models/mobilenetv2-12.onnx`，就能開始量測。

`fetch_models.py` 會下載三個公開模型（Apache-2.0，共 17 MB）並核對 SHA-256。沒有網路時，可以用 `examples/make_models.py` 產生兩個小模型。

**使用 Docker：**

```console
$ docker compose up --build                                          # CPU
$ docker compose -f compose.yaml -f compose.gpu.yaml up --build      # NVIDIA GPU
```

**不開網頁：**

```console
$ uv run --no-sync edgegauge gate data/models/mobilenetv2-12.onnx data/models/mobilenetv2-12-int8.onnx
```

## 功能

- **先檢查模型再使用。** 記錄名稱、版本、SHA-256、輸入與輸出，並在每個後端實際推論一次。檔案損壞、使用自訂算子或引用其他檔案的模型會被拒絕。
- **分開量不同的時間：** 載入、首次推論、推論、端到端，並提供 p50、p95、p99、吞吐量、錯誤率，以及 CPU、記憶體和 GPU 用量。
- **看得出模型實際在哪裡執行。** ONNX Runtime 顯示使用 CUDA 時，大部分算子可能仍在 CPU 上；GPU 無法啟動時，它也會自己改用 CPU。前者會顯示出來，後者會直接判為不可用。
- **謹慎判斷退步。** 變慢的幅度要超過門檻，而且每一輪都變慢，才算退步。各輪結果不一致時會顯示「還不清楚」；工作內容或機器不同時不下判定。
- **可以重現。** 設定、環境、輸入資料的雜湊值和每一筆樣本都會保存，也能匯出。`edgegauge reproduce` 可以在另一台機器重跑匯出的測試。
- **不會失控。** 每一輪都是獨立程序，有時間與記憶體上限。測試依序執行，可以取消，重新啟動後佇列還在。

![單次測試的結果：延遲表、資源用量與所有樣本的分布](docs/images/run.png)

## 實測結果

MobileNetV2 在 Intel Core i7-12700KF 與 NVIDIA RTX 3090 上，每次推論一張影像：

| 權重 | 後端 | p50 | p99 | 每秒影像數 | 載入時間 | 相對第一列的判定 |
|---|---|---:|---:|---:|---:|---|
| 32 位元 | CPU | 1.98 ms | 3.80 ms | 479 | 28 ms | |
| 8 位元 | CPU | 1.16 ms | 2.42 ms | 809 | 16 ms | 較快 |
| 32 位元 | CUDA | 1.27 ms | 2.50 ms | 731 | 285 ms | 較快 |
| 8 位元 | CUDA | 1.54 ms | 2.89 ms | 618 | 268 ms | 較快，但比放在 CPU 上慢 |

最後一列正是需要 EdgeGauge 的情況。這個 8 位元模型看起來「跑在 CUDA 上」，但 68 個算子有 65 個沒有 GPU 版本，仍留在 CPU，多出來的只有搬資料的時間。模型頁在量測前就會顯示這件事：

![8 位元模型頁：選擇 CUDA 時，68 個節點有 65 個留在 CPU](docs/images/model.png)

在限制兩顆 CPU 的容器裡，同一個 32 位元模型每秒可處理 311 張影像。如果照 ONNX Runtime 預設的執行緒數，只剩 24 張，因為十個執行緒在搶兩顆 CPU。EdgeGauge 會自動調整執行緒數並記錄下來。

[完整結果](docs/results.md)還包含不同 batch size、多個客戶端、重複量測的差異，以及和直接呼叫 ONNX Runtime 的對照。

## 文件（英文）

- [命令列、CI 與 API](docs/usage.md)
- [量測方法](docs/methodology.md)，以及怎樣才算退步
- [架構](docs/architecture.md)、設計取捨、安全性，以及如何加入 TensorRT
- [完整實測結果](docs/results.md)

## 限制

- 只量速度與記憶體，**不量準確度**。
- 後端目前有 ONNX Runtime 的 CPU 和 CUDA，TensorRT、OpenVINO 等[尚未實作](docs/architecture.md#add-a-backend)。
- 輸入是隨機產生的，還不能上傳自己的樣本。
- 模型必須是單一檔案，輸入必須是張量。外部權重、文字輸入、sequence 和 map 會被拒絕。
- 給一個人在一台機器上使用，沒有登入功能，請不要開放到網路上。
- GPU 使用率與記憶體是整張卡的數值。

已在 WSL2（Python 3.11 與 3.13）、Windows 11 原生環境、CPU 與 GPU 容器，以及模擬的 ARM64 上測試。尚未在 Raspberry Pi、Jetson 等實體 ARM 開發板上測試。

## 授權

[MIT](LICENSE)。內附檔案沿用各自的授權：[Preact 與 htm](src/edgegauge/web/vendor/htm-preact.LICENSE)、[B612 字型](src/edgegauge/web/vendor/b612.LICENSE)。
