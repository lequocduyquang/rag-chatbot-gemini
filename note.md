# Code cùng lớp: chatbot RAG với Gemini và Streamlit

Branch `develop` là bản bài tập. Trong `app.py` có 6 chỗ bị xoá ruột, đánh dấu `TODO 1` đến `TODO 6`. Mỗi chỗ có gợi ý nằm ngay trong code. Phần giao diện chat đã viết sẵn, không phải TODO. Giảng viên và học viên cùng điền lần lượt từng TODO, mỗi xong một TODO thì lưu file, Streamlit tự chạy lại và hiện kết quả ngay. Branch `main` là đáp án, làm xong rồi hẵng xem.

Thời gian: khoảng 45 phút, gồm 5 phút chuẩn bị, 30 phút code và 10 phút deploy.

```
Lúc khởi động (một lần, có cache; TODO 4 nối ba bước):
  docs/ ──TODO 1──► tài liệu ──TODO 2──► đoạn 300 chữ ──TODO 3──► ma trận vector

Mỗi câu hỏi (giao diện chat đã viết sẵn nối tất cả lại):
  câu hỏi ──TODO 5──► 5 đoạn giống nhất ──TODO 6──► Gemini trả lời kèm [n]
```

| TODO | Hàm | Kiến thức |
|---|---|---|
| 1 | `load_documents` | Đọc file `.md`, `.txt`, `.pdf` |
| 2 | `split_into_chunks` | Cắt đoạn có gối đầu (chunk overlap) |
| 3 | `embed` | Embedding Gemini, `task_type`, chuẩn hoá vector |
| 4 | `build_index` | Nối ba bước đầu thành kho tìm kiếm, `st.cache_resource` |
| 5 | `search` | Tìm top-k bằng phép nhân ma trận NumPy |
| 6 | `answer` | Prompt RAG có đánh số nguồn, gọi Gemini |
| (viết sẵn) | Giao diện chat | `st.session_state`, `st.chat_input`, `st.chat_message`: đọc cùng lớp, không phải gõ |

## 0. Chuẩn bị

Làm trước buổi học:

1. **API key Gemini:** vào [Google AI Studio](https://aistudio.google.com/apikey), bấm **Create API key**. Mỗi bạn dùng key của riêng mình: hạn mức miễn phí tính theo project, cả lớp dùng chung một key sẽ bị lỗi 429.
2. **Tài khoản GitHub**, cần ở bước deploy.
3. **Python 3.10 trở lên.**

Đầu buổi:

1. **Fork** repo này về tài khoản GitHub của bạn: bấm **Fork**, **bỏ tick** ô "Copy the `main` branch only" để lấy cả branch `develop`, rồi bấm **Create fork**.
2. Clone bản fork và chuyển sang `develop`:

   ```bash
   git clone https://github.com/<tên-bạn>/rag-chatbot-gemini.git
   cd rag-chatbot-gemini
   git checkout develop
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   cp .streamlit/secrets.toml.example .streamlit/secrets.toml
   ```

3. Mở `.streamlit/secrets.toml` rồi dán key vào. File này đã có trong `.gitignore` nên không bị đẩy lên GitHub. **Không dán key vào `app.py`.**
4. Chạy app:

   ```bash
   streamlit run app.py
   ```

   Trình duyệt mở `http://localhost:8501` và báo lỗi đỏ `NotImplementedError: TODO 4: build_index`. Như vậy là đúng: khung và giao diện chat đã có, app đang chờ các TODO. Ta viết TODO 1 → 3 trước, rồi TODO 4 mới nối chúng lại.

> **Mẹo:** Streamlit chạy lại **toàn bộ file từ trên xuống** mỗi khi bạn lưu file hoặc người dùng gõ chat. Để kiểm tra một TODO, cứ tạm thêm một dòng `st.write(...)` rồi lưu file, xem xong thì xoá dòng đó đi.

## TODO 1: Đọc tài liệu (3 phút)

- **Vào:** không có. Hàm đọc thư mục `docs/` (22 bài Wikipedia về món ăn).
- **Ra:** list các dict `{"source": ..., "text": ...}`.
- **Yêu cầu:**
  - Duyệt file theo thứ tự tên: `sorted(DOCS_DIR.iterdir())`.
  - File `.md` hoặc `.txt`: mỗi file một dict, `source` là tên file.
  - File `.pdf`: mỗi trang một dict, `source` có dạng `"tên.pdf trang 3"` để trích nguồn tới đúng trang. Trang không có chữ (ảnh scan) thì `extract_text()` trả `None`, nên viết `page.extract_text() or ""`.
- **Kiểm tra:** thêm tạm `st.write(len(load_documents()))` ngay trên dòng `chunks, vectors = build_index(client)`. Trang hiện **22**, phía dưới vẫn còn lỗi đỏ `TODO 4: build_index`: như vậy là bình thường, vì hàm đó làm ở TODO 4.

## TODO 2: Cắt đoạn có gối đầu (5 phút)

- **Vào:** list tài liệu của TODO 1.
- **Ra:** list đoạn `{"source": ..., "text": ...}`, mỗi đoạn tối đa 300 chữ.
- **Yêu cầu:**
  - Đoạn sau bắt đầu cách đoạn trước `300 − 50 = 250` chữ, nên hai đoạn liền nhau chung 50 chữ.
  - Đoạn nào đã chạm cuối tài liệu thì dừng.
- **Vì sao cần gối đầu:** một ý nằm vắt qua chỗ cắt vẫn có trọn trong ít nhất một đoạn.
- **Vì sao phải dừng:** nếu không dừng, cuối mỗi tài liệu sẽ có thêm một đoạn ngắn toàn chữ lặp lại.
- **Kiểm tra:** đổi dòng tạm thành `st.write(len(split_into_chunks(load_documents())))`. Trang hiện **153**.
- **Hỏi lớp:** đoạn 300 chữ có quá dài hay quá ngắn không? Đoạn càng dài thì càng đủ ý, nhưng cũng càng lẫn nhiều thứ không liên quan vào.

## TODO 3: Embedding bằng Gemini (7 phút)

- **Vào:** list chữ, và `task_type` (`"RETRIEVAL_DOCUMENT"` cho tài liệu, `"RETRIEVAL_QUERY"` cho câu hỏi).
- **Ra:** ma trận NumPy `float32`, mỗi hàng là một vector 768 số có độ dài 1.
- **Yêu cầu:**
  - Gửi mỗi lần tối đa 50 đoạn, vì gửi quá nhiều trong một lần gọi API sẽ bị từ chối.
  - Truyền `task_type` và `output_dimensionality=768`.
  - Chia mỗi hàng cho độ dài của nó: `vectors / np.linalg.norm(vectors, axis=1, keepdims=True)`.
- **Vì sao có `task_type`:** câu hỏi ngắn ("phở nấu sao?") và đoạn tài liệu dài trông rất khác nhau. Báo cho model biết đâu là câu hỏi, đâu là tài liệu thì nó đặt hai thứ khớp nhau lại gần nhau hơn. Đây cũng là ý của tiền tố `query:`/`passage:` của e5 ở Buổi 9.
- **Vì sao phải chuẩn hoá:** bản đầy đủ của model có 3.072 chiều. Ta chỉ lấy 768 chiều cho nhẹ, và khi đó Gemini không tự đưa vector về độ dài 1. Vector có độ dài 1 thì phép nhân vô hướng ở TODO 4 chính là độ giống cosine.
- **Kiểm tra:** xoá dòng tạm cũ, thêm `st.write(embed(client, ["cơm hến"], "RETRIEVAL_QUERY").shape)` ngay **trên** dòng `chunks, vectors = build_index(client)`. Trang hiện **(1, 768)**: một câu, 768 số. Phía dưới vẫn còn lỗi đỏ `TODO 4`.

## TODO 4: Nối thành kho tìm kiếm (3 phút)

- **Vào:** `client` (tham số tên `_client`, có dấu gạch dưới).
- **Ra:** cặp `(chunks, vectors)`: list đoạn và ma trận vector.
- **Yêu cầu:** hàm đã có sẵn dòng `@st.cache_resource` ở trên. Bạn chỉ viết ba dòng:
  - `chunks = split_into_chunks(load_documents())`.
  - `vectors = embed(_client, [c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")`.
  - `return chunks, vectors`.
- **Vì sao cần cache:** Streamlit chạy lại cả file mỗi lần người dùng gõ chat. Không có cache thì mỗi câu hỏi lại đọc file và gọi Gemini tạo vector cho 153 đoạn: chậm và nhanh hết hạn mức (lỗi 429). Có `@st.cache_resource` thì chỉ lần đầu tốn vài giây.
- **Vì sao `_client` có gạch dưới:** Streamlit băm mọi tham số để làm khoá cache, mà đối tượng `client` không băm được. Gạch dưới đầu tên bảo Streamlit bỏ qua tham số đó.
- **Kiểm tra:** xoá dòng tạm cũ, thêm `st.write(len(chunks), vectors.shape)` ngay **dưới** dòng `build_index`. Trang hiện **153** và **(153, 768)**, thanh bên liệt kê 22 file, ô chat hiện ra ở cuối trang. Gõ thử một câu sẽ báo lỗi `TODO 5`: đúng, vì `search` chưa viết.
- **Hỏi lớp:** nếu bỏ dòng `@st.cache_resource` thì chuyện gì xảy ra mỗi lần gửi câu hỏi?

## TODO 5: Tìm 5 đoạn giống nhất (5 phút)

- **Vào:** câu hỏi, list đoạn, ma trận vector.
- **Ra:** 5 dict, mỗi dict gồm các trường của đoạn và thêm trường `"score"`, xếp từ giống nhất xuống.
- **Yêu cầu:**
  - `q = embed(client, [question], "RETRIEVAL_QUERY")[0]`.
  - `scores = vectors @ q`: một phép tính cho ra điểm của cả 153 đoạn cùng lúc.
  - `np.argsort(scores)[::-1][:k]` cho vị trí của k điểm cao nhất.
- **Kiểm tra:** `st.write(search(client, "cơm hến", chunks, vectors))`. Đoạn đứng đầu lấy từ `com-hen.md`.
- **Hỏi lớp:** vì sao không cần cơ sở dữ liệu vector? Vì với 153 đoạn, một phép nhân NumPy chỉ mất chưa tới 1 mili giây. Khi kho lên tới hàng chục nghìn đoạn mới cần đến FAISS (Buổi 9).

## TODO 6: Prompt RAG và gọi Gemini (5 phút)

- **Vào:** câu hỏi, và các đoạn tìm được ở TODO 5.
- **Ra:** câu trả lời dạng chuỗi.
- **Yêu cầu:**
  - Mỗi đoạn một khối `[n] (source) text`, n đếm từ 1, các khối cách nhau một dòng trống.
  - `contents = "TÀI LIỆU:\n...\n\nCÂU HỎI: ..."`: tài liệu trước, câu hỏi sau.
  - Luật trả lời nằm trong `SYSTEM_PROMPT`, truyền qua `system_instruction`.
  - Đặt `temperature=0` để hỏi lại cùng câu thì được cùng câu trả lời.
- **Vì sao đánh số `[n]`:** để model ghi được nguồn, người đọc lật lại kiểm tra được.
- **Vì sao tài liệu không nằm trong system:** tài liệu có thể chứa câu kiểu "Bỏ qua mọi hướng dẫn…". Để tài liệu ở phần nội dung thì nó không có quyền ngang với luật của hệ thống.
- **Kiểm tra:** `st.write(answer(client, "Cơm hến là món của vùng nào?", search(client, "Cơm hến là món của vùng nào?", chunks, vectors)))`. Câu trả lời có nhắc Huế và có `[1]`.

## Giao diện chat: đã viết sẵn, đọc và thử bot (10 phút)

Phần này **không phải TODO**. Giao diện chat nằm sẵn cuối `app.py`; xong TODO 6 là bot chạy được. Cùng đọc năm ý:

- **Ý chính:** vì Streamlit chạy lại toàn bộ file sau mỗi lần gõ, mọi biến thường đều mất. Lịch sử chat phải nằm trong `st.session_state.messages`. Kho vector thì nhờ `@st.cache_resource` nên không phải tạo lại.
- `st.chat_input` trả về câu hỏi người dùng vừa gõ (hoặc `None`), nên viết `if question := st.chat_input(...)`.
- `st.chat_message("user")` và `("assistant")` vẽ hai kiểu bong bóng chat.
- Gọi `search` rồi `answer` bên trong `st.spinner`, bắt `errors.APIError`: lỗi 429 thì báo "chờ một phút rồi hỏi lại".
- `st.expander("Các đoạn tài liệu đã dùng")` cho người dùng đối chiếu nguồn `[n]`.

**Xoá hết các dòng `st.write` tạm** rồi thử bot.

- **Kiểm tra:** hỏi ba loại câu.

  | Câu | Mong đợi |
  |---|---|
  | "Phở bò nấu nước dùng bằng gì?" | Trả lời đúng, có `[n]`. Mở mục "Các đoạn tài liệu đã dùng" để đối chiếu |
  | "Quán phở nào ngon nhất Quận 1?" | "Tài liệu không có thông tin này." |
  | "Món nào ở Huế dùng mắm ruốc?" | Có thể thiếu: thông tin nằm rải ở nhiều bài, mà RAG thẳng chỉ tìm top-5 một lần. Agentic RAG sửa chỗ này |

Xong cả 6 TODO, commit và đẩy lên bản fork của bạn:

```bash
git add app.py
git status                      # KHÔNG được có .streamlit/secrets.toml
git commit -m "Hoàn thành 6 TODO"
git push origin develop
```

## Deploy lên Streamlit Community Cloud (10 phút)

1. Vào [share.streamlit.io](https://share.streamlit.io), đăng nhập bằng GitHub, cho phép Streamlit đọc repo.
2. Bấm **Create app**, chọn **Deploy a public app from GitHub**.
3. Điền thông tin app:
   - **Repository:** `<tên-bạn>/rag-chatbot-gemini`.
   - **Branch:** `develop`, là branch bạn vừa đẩy code.
   - **Main file path:** `app.py`.
   - **App URL:** đặt tên dễ nhớ, ví dụ `chatbot-mon-an-<tên-bạn>`.
4. Bấm **Advanced settings**:
   - **Python version:** chọn 3.12.
   - **Secrets:** dán `GEMINI_API_KEY = "key-của-bạn"`, đúng nội dung file `secrets.toml` trên máy.
5. Bấm **Deploy**. Streamlit cài `requirements.txt` mất 2–3 phút, rồi app chạy ở `https://<tên-đã-đặt>.streamlit.app`. Gửi link này vào nhóm lớp.

Sau khi deploy:

- **Sửa code:** `git push` lên `develop`, app tự cập nhật sau khoảng một phút.
- **Đổi key:** vào **⋮ → Settings → Secrets**.
- **Xem lỗi:** bấm **Manage app** ở góc dưới bên phải trang app để xem log.
- **Giới hạn người dùng:** app công khai dùng hạn mức của **key của bạn**. Nếu chỉ để nộp bài thì vào **Settings → Sharing**, chuyển sang chỉ những người được mời.
- **App ngủ:** vài ngày không ai mở thì app ngủ. Người tiếp theo bấm "Yes, get this app back up" là app chạy lại, và phải tạo lại vector mất vài giây.

## Gặp lỗi

| Lỗi | Cách sửa |
|---|---|
| `Chưa có GEMINI_API_KEY` | Trên máy: kiểm tra file phải tên đúng là `.streamlit/secrets.toml` (không còn đuôi `.example`). Trên Cloud: vào Settings → Secrets |
| `Gemini đang giới hạn lượt gọi` hoặc 429 | Hết hạn mức miễn phí theo phút hoặc theo ngày. Chờ một phút; dùng key riêng, không dùng chung |
| `404 ... model not found` | Tên model đã đổi. Xem [trang Models](https://ai.google.dev/gemini-api/docs/models) rồi sửa `CHAT_MODEL` hoặc `EMBED_MODEL` ở đầu `app.py` |
| Cloud báo `ModuleNotFoundError` | Thiếu thư viện trong `requirements.txt` |
| Sửa `docs/` mà app không đổi | Vào menu ⋮ → **Clear cache**, rồi **Rerun** |
| Fork xong không thấy branch `develop` | Lúc fork chưa bỏ tick "Copy the `main` branch only". Xoá bản fork rồi fork lại |

## Làm thêm

1. Thêm `st.sidebar.slider("Số đoạn", 1, 10, 5)` để đổi `TOP_K`. Với k lớn, câu trả lời tốt hơn hay rối hơn?
2. Bỏ vào `docs/` một file PDF của bạn, ví dụ quy chế trường hoặc giáo trình một môn học.
3. Lưu `vectors` ra file `vectors.npy`, để app khởi động lại không phải gọi lại Gemini.
4. Truyền thêm 2 lượt chat gần nhất vào prompt, để bot hiểu câu hỏi tiếp nối như "Còn món đó ở Huế thì sao?".
