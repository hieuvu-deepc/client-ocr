# PlateReader – PCF đọc biển số VN ngay trên thiết bị

Code component (PCF) cho canvas app. Component tự mở camera ngay trong app (`getUserMedia`, không mở ứng dụng camera ngoài), tìm biển số và đọc ký tự hoàn toàn trên điện thoại:

- Tìm biển số: YOLOv9-t 384 ([open-image-models](https://github.com/ankandrew/open-image-models))
- Đọc ký tự: `cct-xs-v2-global` ([fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr))
- Trọng số của cả hai model lưu dạng int8 (`*.w8.onnx`), lúc chạy giải nén về float32. Kết quả trên ảnh test giống model gốc.
- Runtime: onnxruntime-web 1.31.1, chạy WASM một luồng

Không có backend và không gọi dịch vụ bên ngoài (`external-service-usage enabled="false"`). WASM và model được nén zip, mã hóa base64 rồi **nhúng thẳng vào `bundle.js`** (khoảng 8,9 MB). Như vậy không còn file resource rời: trước đây canvas app trên điện thoại không tải được các file này.

## Cấu trúc
```
pcf/
  PlateReader/                 # project PCF
    PlateReader/index.ts       # UI camera trong app, nút chụp, chọn ảnh khi không có camera
    PlateReader/engine.ts      # tìm biển + đọc ký tự + định dạng biển VN
    PlateReader/embedded/      # (tự sinh) modelPack.ts = gói model base64
    scripts/pack-assets.js     # đóng gói wasm + ../../models/*.w8.onnx thành embedded/modelPack.ts
    scripts/quantize-weights.py # tạo *.w8.onnx (trọng số int8) từ model gốc
    webpack.config.js          # không cho webpack xuất thêm file .wasm/.mjs thừa
    test/engine.test.mts       # test engine trong Node
```

## 1. Chuẩn bị môi trường (admin, làm một lần)
- Power Platform admin center → Environments → *môi trường* → Settings → Product → **Features** → bật **"Allow publishing of canvas apps with code components"**.
- Nâng giới hạn kích thước file (web resource) lên **≥ 10 MB**, vì `bundle.js` khoảng 8,9 MB và mặc định chỉ cho 5 MB.

## 2. Đưa component lên môi trường (`pac pcf push`)
```
cd pcf/PlateReader
pac auth create --environment https://<org>.crm5.dynamics.com   # một lần
npm run upload    # tăng version (manifest + VERSION trong index.ts) rồi pac pcf push --solution-unique-name HieuTestSolution
```
- Trên DEEP C DEV, control là `hr_DeepC.PlateReader`, nằm trong solution `HieuTestSolution` (publisher "Dev", prefix `hr`). Push với publisher khác sẽ lỗi *"already created by another publisher"*.
- `PlateReader.pcfproj` đặt `PcfBuildMode = development`. Lý do: chế độ `production` của `pcf-scripts` chặn mọi bundle trên 5 MB (lỗi pcf-1045, không cấu hình được), mà bundle ở đây khoảng 8,9 MB.
- Canvas app chỉ nhận bản mới khi version tăng. `npm run upload` tự tăng số cuối (`scripts/bump-version.js`). Chỉ muốn tăng version mà không push thì chạy `npm run bump`.

## 3. Dùng trong canvas app
1. Mở app → **Insert → Get more components → Code** → chọn **Plate Reader (VN)** → Import.
2. Insert → Code components → **PlateReader**. Kéo cho to (ví dụ cả màn hình, hoặc khoảng 400×600).
3. Ví dụ Power Fx:

| Mục đích | Công thức |
|---|---|
| Hiển thị kết quả | `lblPlate.Text = PlateReader1.PlateText` |
| Xử lý khi có kết quả mới | `PlateReader1.OnChange = If(PlateReader1.Status = "done", Set(varPlate, PlateReader1.PlateText); Notify("Biển số: " & PlateReader1.PlateText, NotificationType.Success))` |
| Ảnh đã chụp / ảnh biển số | `imgPhoto.Image = PlateReader1.PhotoImage` · `imgPlate.Image = PlateReader1.PlateImage` |
| Tắt camera khi rời màn hình | `PlateReader1.CameraOn = varCamOn` (đặt `varCamOn` = true trong OnVisible, false trong OnHidden) |

Khi component khởi động, mô hình được tải ngay (có thanh tiến trình). Nút chụp bị khóa cho tới khi `Status = "ready"`; nếu tải lỗi thì hiện nút "Thử lại". Người dùng bấm nút chụp → component đọc biển và hiện kết quả kèm nút "Chụp lại". `OnChange` cũng chạy khi `Status` đổi (loading → ready…). Muốn chỉ bắt kết quả mới thì kiểm tra `Status = "done"` hoặc theo dõi `ScanId`.

### Property
| Vào | Kiểu | Mặc định | Ý nghĩa |
|---|---|---|---|
| CameraOn | Boolean | true | Bật/tắt camera |

| Ra | Ý nghĩa |
|---|---|
| PlateText | `51F-866.88` (đã định dạng) |
| PlateRaw | `51F86688` |
| Confidence | 0..1 |
| Region | quốc gia model dự đoán (`Vietnam`…) |
| PlateImage / PhotoImage | data URI ảnh biển số (PNG) / ảnh chụp (JPEG, tối đa 1280 px) |
| ScanId | tăng 1 mỗi lần có kết quả mới |
| Status | `loading` / `ready` / `done` / `error: …` |

## 4. Build lại / thử trên máy tính
```
cd pcf/PlateReader
npm install
npm start watch            # test harness http://localhost:8181 (dùng webcam)
npm run test:engine -- <ảnh1> <ảnh2>   # test engine trong Node (cần ../../node_modules/sharp)
npm run test:far                      # giả lập biển ở xa/gần: so cách cũ (1 lượt) với findPlates
```
`npm run build` tự chạy `scripts/pack-assets.js` để đóng gói lại model từ `../../models/*.w8.onnx`. Nếu đổi model, chạy lại bước lưu int8 (cần Python có `onnx` và `numpy`):
```
python scripts/quantize-weights.py ../../models/<model>.onnx ../../models/<model>.w8.onnx
```

## Hỏi quyền camera
- Android: app Power Apps nhớ quyền camera, chỉ hỏi lần đầu.
- iOS: app Power Apps hỏi lại mỗi lần mở app. Component không bỏ qua được hộp thoại này, chỉ Microsoft sửa được.

## Lưu ý
- **Biển ở xa:** mô hình tìm biển chỉ nhìn ảnh 384×384, nên biển nhỏ trong khung hình dễ bị bỏ sót. `findPlates` (trong `engine.ts`) tìm trên cả khung hình trước. Nếu không thấy, hoặc biển quá nhỏ, nó tìm tiếp ở vùng giữa (1/2 rồi 1/4 khung), rồi dò lại quanh biển trên ảnh phóng to để có khung chính xác. Biển ở gần chỉ cần 1 lượt, biển ở xa tối đa 4 lượt. Kiểm tra bằng `npm run test:far`.
- **Offline:** component không cần mạng, vì model và WASM nằm sẵn trong `bundle.js`, không gọi dịch vụ nào bên ngoài. Đã thử trên app Power Apps mobile: tắt mạng, app vẫn hoạt động. Nếu app ghi kết quả vào nguồn dữ liệu thì phần đó vẫn phải tự xử lý offline (`SaveData`/`LoadData` hoặc offline profile của Dataverse).
- Model nằm sẵn trong `bundle.js`, nên không cần tải file nào riêng. Lúc khởi động chỉ mất thời gian giải nén và khởi tạo model (khoảng 0,5 giây trên PC, trên điện thoại sẽ lâu hơn).
- `cct_xs_v2` nhỏ hơn nhưng kém `cct_s_v2` một chút. Trong 4 ảnh test, bản xs đọc sai 1 ảnh tổng hợp (`51F86688` thành `E1F86688`), bản s đọc đúng cả 4. Muốn đổi sang s thì sửa `ocr.onnx`/`ocr.yaml` trong `scripts/pack-assets.js`; khi đó `bundle.js` khoảng 9,7 MB, vẫn dưới 10 MB.
- Nếu WebView của Power Apps mobile không cho dùng camera trong app, component hiện nút **"Chụp / chọn ảnh"** để dùng `<input capture>` thay thế.
- Chưa test trực tiếp trong app Power Apps mobile và trong test harness; mới test engine trong Node.
- Biển 2 dòng (xe máy) chưa được kiểm thử.
