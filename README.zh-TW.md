# EdgeGauge

新版模型在**你的裝置**上真的比較快嗎？快多少？

EdgeGauge 可以登錄 ONNX 模型、用可重現的設定量測推論效能，並比較不同版本、不同執行環境，或不同 batch size。從裝了顯示卡的 PC 到 Jetson Nano 都能用，提供網頁介面、HTTP API 和命令列；模型變慢時，命令列可以讓 CI 失敗。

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

EdgeGauge 補的是中間這一段。推論交給 ONNX Runtime 和 TensorRT，它負責模型登錄、可重現的量測、保存原始樣本，以及一個可以追問理由的判定。

## 快速開始

需要先安裝 [uv](https://docs.astral.sh/uv/)，沒有 Python 時它會一併安裝。

```console
$ git clone https://github.com/KageRyo/edgegauge && cd edgegauge
$ uv sync --extra cpu            # NVIDIA GPU 用 --extra gpu；Linux 可再加 --extra tensorrt（4 GB）
$ uv run --no-sync python examples/fetch_models.py
$ uv run --no-sync edgegauge serve
```

開啟 <http://127.0.0.1:8765>，加入 `data/models/mobilenetv2-12.onnx`，就能開始量測。

`fetch_models.py` 會下載三個公開模型（Apache-2.0，共 17 MB）並核對 SHA-256。沒有網路時，可以用 `examples/make_models.py` 產生兩個小模型。

**在 Jetson 上：** 請看 [Jetson 安裝說明](docs/jetson.md)。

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
- **分開量不同的時間：** 建立 TensorRT engine、載入、首次推論、推論、端到端，並提供 p50、p95、p99、吞吐量、錯誤率，以及 CPU、記憶體和 GPU 用量；硬體有感測器時，也記錄溫度、時脈和功耗。
- **看得出模型實際在哪裡執行。** ONNX Runtime 顯示使用 CUDA 時，大部分算子可能仍在 CPU 上；GPU 無法啟動時，它也會自己改用 CPU。前者會逐一列出算子，後者會直接判為不可用。
- **確認 GPU 算得對。** 每次在 GPU 上量測前，都先拿一筆結果和 CPU 比對，差太多就會警告。
- **謹慎判斷退步。** 變慢的幅度要超過門檻，而且每一輪都變慢，才算退步。各輪結果不一致時會顯示「還不清楚」；工作內容或機器不同時不下判定。
- **可以重現。** 設定、環境、輸入資料的雜湊值和每一筆樣本都會保存，也能匯出。`edgegauge reproduce` 可以在另一台機器重跑匯出的測試。
- **不會失控。** 每一輪都是獨立程序，有時間與記憶體上限。測試依序執行，可以取消，重新啟動後佇列還在。

![Jetson Nano 上的一次測試：延遲表、建立 engine、載入、首次推論、資源用量，以及所有樣本的分布](docs/images/run.png)

## 實測結果

MobileNetV2，每次推論一張影像，數字是 5 輪、每輪 500 次推論的中位數。兩台機器用的是同一份模型檔和同一份輸入資料。

**桌機：** Intel Core i7-12700KF、NVIDIA RTX 3090、ONNX Runtime 1.32、TensorRT 11.5

| 權重 | CPU | CUDA | TensorRT |
|---|---:|---:|---:|
| 32 位元 | 2.05 ms | 1.30 ms | 0.62 ms |
| 16 位元 | | 1.24 ms | 0.62 ms |
| 8 位元，QOperator 格式 | 1.17 ms | 1.58 ms，68 個節點有 65 個在 CPU | 不接受 |
| 8 位元，QDQ 格式 | 5.15 ms | 3.60 ms | 0.60 ms |

**Jetson Nano 2 GB：** 4 核 Cortex-A57、Maxwell GPU、JetPack 4.6.1、功耗模式 MAXN、ONNX Runtime 1.28、TensorRT 8.2

| 權重 | CPU | CUDA ¹ | TensorRT |
|---|---:|---:|---:|
| 32 位元 | 42.9 ms | 24.6 ms | 14.2 ms |
| 16 位元 | | 22.6 ms | 14.0 ms |
| 8 位元，QOperator 格式 | 20.9 ms | 40.7 ms，大多在 CPU | 不接受 |
| 8 位元，QDQ 格式 | 43.3 ms | 356 ms | 這顆 GPU 不支援 8 位元 |

¹ 新版 ONNX Runtime 沒有給這塊板子的 CUDA 版本，所以用[另一支腳本](docs/jetson.md#cuda)和 ONNX Runtime 1.10 量測。

- **TensorRT 在兩台機器上都最快，但啟動慢。** 建立 engine 在桌機要 28 秒，在 Jetson 要 74 秒；Jetson 上開啟 engine 加第一次推論還要再 18 秒。
- **8 位元模型「跑在 CUDA 上」可能比 CPU 還慢。** 使用 QOperator 格式時，68 個節點有 65 個沒有 GPU 版本，仍留在 CPU。EdgeGauge 在量測前就會顯示：

![8 位元模型頁：選擇 CUDA 時，68 個節點有 65 個留在 CPU](docs/images/model.png)

- **跑得快，結果也可能是錯的。** Jetson 上的 TensorRT 8.2 接受 16 位元模型，速度正常，輸出卻是錯的。EdgeGauge 已經避開這個問題，並且在每次 GPU 量測前，先拿一筆結果和 CPU 比對。

[完整結果](docs/results.md)列出 p95、p99、吞吐量、載入時間、記憶體、溫度和功耗，也包含不同 batch size、多個客戶端、限制兩顆 CPU 的容器、重複量測的差異，以及和直接呼叫 ONNX Runtime 的對照。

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
