# 이 파일은 VLLM 을 이용해 serving 중인 LLM 에 openai api 형식으로 접근하여 정답을 얻어내는 과정을 가정한다.
# vllm serving IP 와 모델 이름, 검색 결과 파일 위치, output 파일 위치를 입력으로 받아서, LLM 에 질의한 다음 결과 파일을 output 파일 위치에 저장한다.
