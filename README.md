# Bài 03: Chatbot RAG miễn phí với Gemini và Streamlit

Repo có hai branch. `main` là đáp án hoàn chỉnh. `develop` là bản bài tập có 6 TODO, kèm file `note.md` hướng dẫn code cùng lớp từng bước và cách deploy. **Học viên làm theo `note.md` trên branch `develop`.**

Trong bài này ta tự code một chatbot hỏi đáp về món ăn Việt Nam, rồi đưa lên mạng để ai có link cũng dùng được. Bài làm cùng lớp trong khoảng 45 phút và không tốn tiền: Gemini API có gói miễn phí, Streamlit Community Cloud cũng miễn phí.

```
Lúc khởi động (chạy một lần, có cache):
  docs/*.md, *.pdf ──► cắt đoạn 300 chữ ──► Gemini embedding ──► ma trận vector (NumPy)

Mỗi câu hỏi:
  câu hỏi ──► Gemini embedding ──► nhân vô hướng, lấy 5 đoạn giống nhất
          ──► prompt "TÀI LIỆU [1]..[5] + CÂU HỎI" ──► Gemini trả lời kèm [n]
```

Ta không dùng cơ sở dữ liệu vector. Với vài trăm đoạn, một ma trận NumPy là đủ, mà còn dễ hiểu hơn. Lúc kho lên tới hàng chục nghìn đoạn mới cần đến FAISS (Buổi 9) hay Qdrant, Chroma.

| File | Nội dung |
|---|---|
| `app.py` | Toàn bộ app, khoảng 140 dòng, chia làm 6 bước có ghi chú `# Bước n` |
| `docs/` | 22 bài Wikipedia tiếng Việt về món ăn (CC BY-SA 4.0). Muốn thêm thì bỏ file `.md`, `.txt` hoặc `.pdf` vào đây |
| `requirements.txt` | 4 thư viện: `streamlit`, `google-genai`, `numpy`, `pypdf` |
| `.streamlit/secrets.toml.example` | Mẫu file chứa API key |

## 1. Chuẩn bị (5 phút, nên làm trước buổi học)

1. **Lấy API key:** vào [Google AI Studio](https://aistudio.google.com/apikey), đăng nhập bằng tài khoản Google, bấm **Create API key** rồi chép key lại.
2. **Có tài khoản GitHub:** cần ở mục 4, khi đưa app lên mạng.
3. **Python 3.10 trở lên** trên máy.

> **Giữ key bí mật.** Ai có key là dùng được hạn mức của bạn. Đừng dán key vào code, vào notebook hay vào nhóm chat, và đừng commit nó lên GitHub. Key chỉ nằm trong `.streamlit/secrets.toml`, mà file này đã có sẵn trong `.gitignore`.
>
> **Không đưa tài liệu mật vào gói miễn phí.** Ở gói miễn phí, Google có thể dùng dữ liệu bạn gửi lên để cải thiện sản phẩm. Bài này chỉ dùng bài Wikipedia công khai nên không sao.

## 2. Chạy trên máy

```bash
git clone https://github.com/lequocduyquang/rag-chatbot-gemini.git
cd rag-chatbot-gemini
python -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate
pip install -r requirements.txt

cp .streamlit/secrets.toml.example .streamlit/secrets.toml
# mở .streamlit/secrets.toml rồi dán key vào

streamlit run app.py                   # trình duyệt tự mở http://localhost:8501
```

Lần đầu chạy, app gửi khoảng 150 đoạn sang Gemini để tạo vector, mất vài giây. Ở các lần sau trong cùng phiên chạy, `st.cache_resource` giữ lại kết quả nên không gọi lại.

## 3. Code cùng lớp (35 phút)

Cả lớp chạy `git checkout develop`. Ở branch này, `app.py` đã có sẵn khung, còn 6 chỗ bị xoá ruột đánh dấu `TODO 1` đến `TODO 6`; phần giao diện chat đã viết sẵn. Giảng viên và học viên điền lần lượt từng TODO theo `note.md`. Sau mỗi TODO, lưu file là Streamlit tự chạy lại, nên cả lớp thấy kết quả ngay. Bảng dưới là tóm tắt; `note.md` ghi chi tiết từng bước.

| Phút | Bước | Gõ gì | Thấy gì trên trang |
|---|---|---|---|
| 3 | Khung | Các dòng `import`, `st.title`, hàm `get_api_key`, rồi `client = genai.Client(...)` | Tiêu đề hiện ra. Nếu thiếu key thì app báo lỗi rõ ràng |
| 5 | 1 + 2 | `load_documents`, `split_into_chunks`. Tạm thêm `st.write(len(split_into_chunks(load_documents())))` | `153`. Hỏi lớp: vì sao các đoạn cần gối lên nhau? |
| 7 | 3 | `embed`. Tạm thêm `st.write(embed(client, ["cơm hến"], "RETRIEVAL_QUERY").shape)` | `(1, 768)`. Giải thích `task_type`: tài liệu và câu hỏi được mã hoá theo hai cách khác nhau. Lấy 768 chiều thì phải tự chuẩn hoá vector |
| 3 | 4 | `build_index` (đã có sẵn `@st.cache_resource`). Tạm thêm `st.write(len(chunks), vectors.shape)` | `153` và `(153, 768)`, ô chat hiện ra. Hỏi lớp: bỏ cache thì mỗi câu hỏi tốn gì? |
| 5 | 5 | `search`. Tạm thêm `st.write(search(client, "cơm hến", chunks, vectors))` | 5 đoạn kèm điểm, đoạn đứng đầu lấy từ `com-hen.md` |
| 5 | 6 | `SYSTEM_PROMPT`, `answer` | Một câu trả lời có `[1]`. Đối chiếu với prompt ở bài 03 của Buổi 10: tài liệu đặt trước, câu hỏi đặt sau, đánh số nguồn |
| 7 | Chat | Giao diện đã viết sẵn: cùng đọc `st.session_state`, `st.chat_input`, `st.chat_message`, `st.expander`. Xoá các dòng `st.write` đã thêm tạm | Chatbot hoàn chỉnh |

Hỏi thử ba loại câu sau:

- Câu có trong tài liệu: "Phở bò nấu nước dùng bằng gì?"
- Câu không có trong tài liệu: "Quán phở nào ngon nhất Quận 1?" Bot phải trả lời "Tài liệu không có thông tin này."
- Câu cần nối hai bài: "Món nào ở Huế dùng mắm ruốc?" RAG thẳng lấy top-5 một lần nên có thể sót. Đây là chỗ nối sang Agentic RAG trong phần lý thuyết.

**Streamlit chạy lại toàn bộ file từ trên xuống mỗi khi người dùng làm gì đó**, ví dụ gõ chat hay bấm nút. Vì vậy cần hai thứ:

- `st.session_state` giữ lại lịch sử chat giữa các lần chạy.
- `st.cache_resource` giữ lại kho vector, để không phải tạo lại mỗi lần.

## 4. Đưa lên Streamlit Community Cloud (10 phút)

1. **Đưa code về GitHub của bạn.** Bấm **Fork** trên trang repo này. Muốn lấy cả `develop` thì bỏ tick ô "Copy the `main` branch only". Sửa code xong thì đẩy lên bản fork. Trước khi commit, chạy `git status` để chắc chắn **không có `.streamlit/secrets.toml`** trong danh sách.
2. Vào [share.streamlit.io](https://share.streamlit.io), đăng nhập bằng GitHub, bấm **Create app**, rồi chọn **Deploy a public app from GitHub**.
3. Điền thông tin app:
   - **Repository:** bản fork của bạn.
   - **Branch:** `main` nếu chạy đáp án, `develop` nếu chạy bản bạn tự code.
   - **Main file path:** `app.py`.
4. Bấm **Advanced settings**:
   - **Python version:** chọn 3.12.
   - **Secrets:** dán nguyên nội dung file `secrets.toml` của bạn: `GEMINI_API_KEY = "..."`.
5. Bấm **Deploy**. Khoảng 2–3 phút sau app có link dạng `https://<tên>.streamlit.app`. Gửi link này cho bạn bè hỏi thử.

Muốn sửa app thì cứ `git push`, Streamlit Cloud tự cập nhật. Muốn đổi key thì vào **Settings → Secrets** của app.

> App công khai dùng key của bạn. Người lạ hỏi nhiều thì hạn mức của bạn cũng hết. Nếu chỉ để nộp bài, vào **Settings → Sharing** và chỉ mời những người cần xem.

## 5. Gặp lỗi

| Lỗi | Cách sửa |
|---|---|
| `Chưa có GEMINI_API_KEY` | Chạy trên máy: kiểm tra đã có file `.streamlit/secrets.toml` chưa (phải đúng tên, không còn đuôi `.example`). Chạy trên Cloud: vào Settings → Secrets |
| `Gemini đang giới hạn lượt gọi` (lỗi 429) | Gói miễn phí giới hạn số lượt gọi mỗi phút và mỗi ngày, tính theo **project**. Cả lớp dùng chung một project thì hết rất nhanh, nên mỗi người dùng key của riêng mình. Xem hạn mức tại [trang Rate limit](https://aistudio.google.com/rate-limit) |
| `404 ... model not found` | Tên model đã đổi. Mở [trang Models](https://ai.google.dev/gemini-api/docs/models) rồi sửa `CHAT_MODEL` hoặc `EMBED_MODEL` ở đầu `app.py` |
| Cloud báo `ModuleNotFoundError` | Thiếu thư viện trong `requirements.txt`, hoặc `requirements.txt` không nằm cùng thư mục với `app.py` |
| Thêm file vào `docs/` mà app không thấy | Cache vẫn giữ kho cũ. Bấm menu ⋮ → **Clear cache**, rồi **Rerun** |
| PDF đọc ra chữ rỗng | PDF đó là ảnh scan, `pypdf` không đọc được chữ trong ảnh. Hãy dùng PDF có chữ thật |

## 6. Thử thêm (không bắt buộc)

1. Thêm thanh trượt `st.sidebar.slider("Số đoạn", 1, 10, 5)` để đổi `TOP_K`. Câu trả lời tốt hơn hay rối hơn khi k lớn?
2. Thay `docs/` bằng tài liệu của bạn, ví dụ quy chế trường hoặc tài liệu một môn học dạng PDF.
3. Mỗi lần app khởi động lại (trên Cloud, app ngủ sau vài ngày không ai dùng, có người mở lại thì khởi động lại), app phải gọi Gemini để tạo lại toàn bộ vector. Hãy lưu `vectors` ra file `vectors.npy` bằng `np.save`, commit file đó lên, rồi sửa `build_index` để đọc file này nếu đã có.
4. Truyền thêm 2 lượt chat gần nhất vào prompt, để bot hiểu được câu hỏi tiếp nối như "Còn món đó ở Huế thì sao?".
5. Soạn 10 câu hỏi kèm đáp án đúng, có 2 câu mà tài liệu không có thông tin, rồi đếm xem bot trả lời đúng bao nhiêu câu. Đó là eval tối thiểu của Buổi 9.

## Nguồn

- Ý tưởng bài: [Build a RAG chatbot with free Gemini and Streamlit](https://www.masaischool.com/resources/build/rag-chatbot-free-gemini-streamlit) (Masai School). Bài gốc chỉ mô tả các bước, không có code; code ở đây được viết mới.
- [Gemini API: embeddings](https://ai.google.dev/gemini-api/docs/embeddings), [models](https://ai.google.dev/gemini-api/docs/models). Model dùng trong bài, kiểm tra ngày 13/12/2026: `gemini-3.5-flash-lite` (bản ổn định, có gói miễn phí) và `gemini-embedding-001`.
- [Streamlit: deploy lên Community Cloud](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app), [quản lý secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management).
- Dữ liệu: Wikipedia tiếng Việt, CC BY-SA 4.0. Mỗi file trong `docs/` có ghi link bài gốc và mã phiên bản.
