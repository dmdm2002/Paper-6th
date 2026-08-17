from datasets import load_dataset
# import pyarrow.ipc

# file = "C:/Users/rlawj/.cache/huggingface/datasets/donkeymouse___ther_a-r2_t2/default/0.0.0/effb2fb32f2955ad9ff154ab80c286a2238abdd7/ther_a-r2_t2-train.arrow"

# # 파일 열기 및 테이블로 읽기
# with pyarrow.ipc.open_file(file) as reader:
#     arrow_table = reader.read_all()

# # 판다스 데이터프레임으로 변환
# df = arrow_table.to_pandas()
# print(df.head())


ds = load_dataset(
    "donkeymouse/TherA-R2T2",
    )