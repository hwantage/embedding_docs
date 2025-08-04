# Document Similarity Detector

문서 파일 간의 유사도를 검사하는 프로그램입니다. 주요 기밀 문서들을 미리 임베딩해 놓은 후, 특정 문서가 입력되었을 때 유사한 문서들을 검출할 수 있습니다.

## 주요 특징

- **문서 파일 간 유사도 검사**: 일반적인 RAG와 달리 문장이 아닌 문서 파일 자체의 유사도를 검사
- **다양한 문서 형식 지원**: PDF, DOCX, TXT, Excel(xls, xlsx) 파일 지원
- **BGE-M3 임베딩 모델**: 고성능 다국어 임베딩 모델 사용
- **Qdrant 벡터 데이터베이스**: 빠르고 효율적인 벡터 검색
- **메타데이터 저장**: 파일명, 경로, 크기 등 메타데이터 함께 저장
- **스마트 텍스트 전처리**: 파일 크기에 따른 동적 길이 제한 및 구조 보존
- **대용량 문서 처리**: 최대 200만자까지 처리 가능

## 설치

### 1. 의존성 설치

```bash
uv sync
```

### 2. Qdrant 서버 실행

Docker를 사용하여 Qdrant 서버를 실행합니다:

```bash
docker run -p 6333:6333 -p 6334:6334 -name qdrant_server -v "$(pwd)/qdrant_storage:/qdrant/storage:z" qdrant/qdrant
```

## 사용법

### 1. 문서 임베딩 (Embed Mode)

문서들을 벡터 데이터베이스에 임베딩합니다:

```bash
uv run main.py --mode embed --documents-dir /path/to/documents
```

### 2. 유사 문서 검색 (Search Mode)

입력된 문서와 유사한 문서들을 검색합니다:

```bash
uv run main.py --mode search --query-file /path/to/query_document.pdf --top-k 5
```

### 3. 저장된 문서 목록 조회 (List Mode)

벡터 데이터베이스에 저장된 문서 목록을 확인합니다:

```bash
uv run main.py --mode list
```

## 명령행 옵션

- `--mode`: 실행 모드 (embed/search/list)
- `--documents-dir`: 문서 디렉토리 경로 (embed 모드에서 사용)
- `--query-file`: 검색할 문서 파일 경로 (search 모드에서 사용)
- `--top-k`: 검색 결과 개수 (기본값: 5)
- `--model`: 임베딩 모델명 (기본값: BAAI/bge-m3)
- `--collection`: Qdrant 컬렉션명 (기본값: documents)

## 지원하는 파일 형식

- **PDF** (.pdf): PyPDF2를 사용하여 텍스트 추출
- **DOCX** (.docx): python-docx를 사용하여 텍스트 및 테이블 추출
- **TXT** (.txt): 다양한 인코딩 지원 (UTF-8, CP949, EUC-KR)
- **Excel** (.xlsx, .xls): pandas를 사용하여 모든 시트의 데이터 추출

## 예제

### 문서 임베딩 예제

```bash
# /documents 폴더의 모든 문서를 임베딩
uv run main.py --mode embed --documents-dir ./documents
```

### 유사 문서 검색 예제

```bash
# query.pdf와 유사한 상위 3개 문서 검색
uv run main.py --mode search --query-file ./query.pdf --top-k 3
```

### 결과 예시

```
'./query.pdf'와 유사한 문서들:
================================================================================
1. 파일명: similar_document.pdf
   경로: /path/to/similar_document.pdf
   유사도 점수: 0.8542
   파일 크기: 1,234,567 bytes (1.18 MB)
   내용 길이: 15,432 characters
   처리 통계:
     - 원본 텍스트: 18,500자
     - 처리 후 텍스트: 15,432자
     - 자르기 비율: 83.42%
     - 예상 페이지 수: 7페이지
----------------------------------------
2. 파일명: another_document.docx
   경로: /path/to/another_document.docx
   유사도 점수: 0.7234
   파일 크기: 567,890 bytes (0.54 MB)
   내용 길이: 8,765 characters
----------------------------------------
```

## 프로젝트 구조

```
embed_docs/
├── main.py                 # 메인 프로그램
├── document_processor.py   # 문서 처리 클래스
├── vector_store.py        # 벡터 데이터베이스 관리
├── pyproject.toml         # 프로젝트 설정
└── README.md              # 사용법 설명
```

## 기술 스택

- **임베딩 모델**: BAAI/bge-m3 (Sentence Transformers)
- **벡터 데이터베이스**: Qdrant
- **문서 처리**: PyPDF2, python-docx, pandas
- **언어**: Python 3.9+

## 주의사항

1. Qdrant 서버가 실행 중이어야 합니다.
2. 대용량 문서 처리 시 충분한 메모리가 필요합니다.
3. 첫 실행 시 BGE-M3 모델 다운로드에 시간이 걸릴 수 있습니다.
