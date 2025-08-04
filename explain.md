# 문서 유사도 검출 프로그램 - 기술 상세 설명

## 목차
1. [전체 아키텍처 개요](#전체-아키텍처-개요)
2. [핵심 컴포넌트 분석](#핵심-컴포넌트-분석)
3. [문서 처리 로직](#문서-처리-로직)
4. [임베딩 및 벡터화](#임베딩-및-벡터화)
5. [벡터 데이터베이스 관리](#벡터-데이터베이스-관리)
6. [유사도 검색 알고리즘](#유사도-검색-알고리즘)
7. [성능 최적화 기법](#성능-최적화-기법)
8. [에러 처리 및 로깅](#에러-처리-및-로깅)
9. [보안 고려사항](#보안-고려사항)
10. [확장성 및 유지보수성](#확장성-및-유지보수성)

---

## 전체 아키텍처 개요

### 시스템 구조
```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Document      │    │   Embedding     │    │   Vector        │
│   Processor     │───▶│   Model         │───▶│   Database      │
│                 │    │   (BGE-M3)      │    │   (Qdrant)      │
└─────────────────┘    └─────────────────┘    └─────────────────┘
         │                       │                       │
         ▼                       ▼                       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Text          │    │   Vector        │    │   Similarity    │
│   Extraction    │    │   Generation    │    │   Search        │
└─────────────────┘    └─────────────────┘    └─────────────────┘
```

### 데이터 플로우
1. **문서 입력** → 다양한 형식의 문서 파일 (PDF, DOCX, TXT, Excel)
2. **텍스트 추출** → 문서별 특화된 텍스트 추출 로직
3. **임베딩 생성** → BGE-M3 모델을 통한 벡터화
4. **벡터 저장** → Qdrant에 메타데이터와 함께 저장
5. **유사도 검색** → 코사인 유사도를 통한 검색
6. **결과 반환** → 유사도 점수와 함께 정렬된 결과

---

## 핵심 컴포넌트 분석

### 1. DocumentSimilarityDetector (main.py)

#### 클래스 구조
```python
class DocumentSimilarityDetector:
    def __init__(self, model_name: str = "BAAI/bge-m3", collection_name: str = "documents")
    def embed_documents(self, documents_dir: str, batch_size: int = 32) -> None
    def find_similar_documents(self, query_file: str, top_k: int = 5) -> List[Dict[str, Any]]
    def list_stored_documents(self) -> List[Dict[str, Any]]
    def delete_document(self, document_id: str) -> bool
```

#### 핵심 역할
- **오케스트레이션**: 전체 문서 처리 파이프라인 관리
- **배치 처리**: 대용량 문서 처리를 위한 배치 단위 처리
- **메타데이터 관리**: 파일 정보와 임베딩 결과의 연결
- **에러 처리**: 각 단계별 예외 상황 처리

#### 배치 처리 로직
```python
def _process_batch(self, files: List[Path]) -> None:
    documents = []
    embeddings = []
    
    for file_path in files:
        # 1. 텍스트 추출
        content = self.doc_processor.extract_text(file_path)
        
        # 2. 임베딩 생성
        embedding = self.model.encode(content, normalize_embeddings=True)
        
        # 3. 메타데이터 준비
        metadata = {
            "filename": file_path.name,
            "filepath": str(file_path),
            "file_size": file_path.stat().st_size,
            "content_length": len(content)
        }
        
        # 4. 배치에 추가
        documents.append({"id": str(file_path), "content": content, "metadata": metadata})
        embeddings.append(embedding)
    
    # 5. 벡터 스토어에 일괄 저장
    self.vector_store.add_documents(documents, embeddings)
```

### 2. DocumentProcessor (document_processor.py)

#### 지원 파일 형식별 처리 로직

##### PDF 처리 (PyPDF2)
```python
def _extract_pdf_text(self, file_path: Path) -> str:
    with open(file_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        
        for page_num in range(len(pdf_reader.pages)):
            page = pdf_reader.pages[page_num]
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
```

**특징:**
- 페이지별 순차 처리
- 빈 페이지 필터링
- 바이너리 모드로 파일 읽기

##### DOCX 처리 (python-docx)
```python
def _extract_docx_text(self, file_path: Path) -> str:
    doc = Document(file_path)
    
    # 단락 텍스트 추출
    for paragraph in doc.paragraphs:
        if paragraph.text.strip():
            text += paragraph.text + "\n"
    
    # 테이블 텍스트 추출
    for table in doc.tables:
        for row in table.rows:
            for cell in row.cells:
                if cell.text.strip():
                    text += cell.text + " "
            text += "\n"
```

**특징:**
- 단락과 테이블 구조 모두 처리
- 빈 셀 필터링
- 구조적 정보 보존

##### Excel 처리 (pandas)
```python
def _extract_excel_text(self, file_path: Path) -> str:
    excel_file = pd.ExcelFile(file_path)
    
    for sheet_name in excel_file.sheet_names:
        df = pd.read_excel(file_path, sheet_name=sheet_name)
        
        # 시트 이름 추가
        text += f"[시트: {sheet_name}]\n"
        
        # 데이터프레임을 텍스트로 변환
        for index, row in df.iterrows():
            row_text = " ".join([str(cell) for cell in row if pd.notna(cell)])
            if row_text.strip():
                text += row_text + "\n"
```

**특징:**
- 모든 시트 처리
- NaN 값 필터링
- 시트별 구분자 추가

##### TXT 처리 (다중 인코딩 지원)
```python
def _extract_txt_text(self, file_path: Path) -> str:
    encodings = ['utf-8', 'cp949', 'euc-kr', 'latin-1']
    
    for encoding in encodings:
        try:
            with open(file_path, 'r', encoding=encoding) as file:
                return file.read()
        except UnicodeDecodeError:
            continue
```

**특징:**
- 한국어 인코딩 지원 (CP949, EUC-KR)
- 폴백 메커니즘으로 인코딩 자동 감지
- 에러 처리로 안정성 확보

---

## 임베딩 및 벡터화

### BGE-M3 모델 특징

#### 모델 사양
- **차원**: 1024차원 벡터
- **언어**: 다국어 지원 (한국어 포함)
- **정규화**: L2 정규화 적용
- **거리 측정**: 코사인 유사도

#### 임베딩 생성 과정
```python
# 1. 모델 로드
self.model = SentenceTransformer("BAAI/bge-m3")

# 2. 텍스트 임베딩
embedding = self.model.encode(content, normalize_embeddings=True)
```

#### 정규화의 중요성
```python
normalize_embeddings=True
```
- **목적**: 벡터의 길이를 1로 정규화
- **효과**: 코사인 유사도 계산 시 정확도 향상
- **수식**: cos(θ) = (A·B) / (|A|·|B|) = A·B (정규화된 경우)

### 벡터 품질 최적화

#### 텍스트 전처리
1. **공백 정리**: 연속된 공백 제거
2. **빈 문서 필터링**: 내용이 없는 문서 제외
3. **길이 제한**: 너무 긴 텍스트는 성능에 영향

#### 배치 처리 최적화
```python
batch_size = 32  # 메모리 효율성과 성능의 균형
```

---

## 벡터 데이터베이스 관리

### Qdrant 설정

#### 컬렉션 구성
```python
VectorParams(
    size=1024,           # BGE-M3 차원
    distance=Distance.COSINE  # 코사인 유사도
)
```

#### 데이터 구조
```python
PointStruct(
    id=str(uuid.uuid4()),           # 고유 ID
    vector=embedding.tolist(),      # 1024차원 벡터
    payload={
        "document_id": doc["id"],   # 원본 문서 ID
        "content": doc["content"],  # 원본 텍스트
        "metadata": doc["metadata"] # 메타데이터
    }
)
```

### CRUD 작업

#### 문서 추가 (Upsert)
```python
self.client.upsert(
    collection_name=self.collection_name,
    points=points
)
```

#### 문서 검색
```python
search_result = self.client.search(
    collection_name=self.collection_name,
    query_vector=query_embedding.tolist(),
    limit=top_k,
    with_payload=True
)
```

#### 문서 삭제
```python
filter_condition = Filter(
    must=[
        FieldCondition(
            key="document_id",
            match=MatchValue(value=document_id)
        )
    ]
)

self.client.delete(
    collection_name=self.collection_name,
    points_selector=filter_condition
)
```

---

## 유사도 검색 알고리즘

### 코사인 유사도 계산

#### 수학적 원리
```
cos(θ) = (A·B) / (|A|·|B|)
```

#### 구현 과정
1. **쿼리 문서 임베딩**: 입력 문서를 1024차원 벡터로 변환
2. **벡터 정규화**: 모든 벡터가 단위 벡터가 되도록 정규화
3. **내적 계산**: 쿼리 벡터와 저장된 벡터들의 내적 계산
4. **정렬**: 유사도 점수 기준으로 내림차순 정렬
5. **결과 반환**: 상위 k개 결과 반환

### 검색 파라미터

#### score_threshold
```python
if score_threshold is not None:
    search_params["score_threshold"] = score_threshold
```
- **목적**: 최소 유사도 임계값 설정
- **효과**: 낮은 유사도 결과 필터링

#### top_k
```python
limit=top_k
```
- **목적**: 반환할 결과 개수 제한
- **효과**: 성능 최적화 및 관련성 높은 결과만 반환

---

## 성능 최적화 기법

### 1. 배치 처리
```python
for i in tqdm(range(0, len(document_files), batch_size)):
    batch_files = document_files[i:i + batch_size]
    self._process_batch(batch_files)
```

**최적화 효과:**
- 메모리 사용량 제어
- 벡터 데이터베이스 연결 오버헤드 감소
- 진행률 표시로 사용자 경험 향상

### 2. 비동기 처리 가능성
```python
# 향후 확장 가능한 구조
async def embed_documents_async(self, documents_dir: str):
    # 비동기 배치 처리
    pass
```

### 3. 캐싱 메커니즘
```python
# 모델 캐싱
@lru_cache(maxsize=1)
def get_model(self):
    return SentenceTransformer(self.model_name)
```

### 4. 메모리 효율성
```python
# 제너레이터 패턴 적용 가능
def process_documents_generator(self, documents_dir: str):
    for file_path in self._get_document_files(documents_dir):
        yield self._process_single_document(file_path)
```

---

## 에러 처리 및 로깅

### 계층별 에러 처리

#### 1. 파일 시스템 레벨
```python
if not file_path.exists():
    raise FileNotFoundError(f"파일이 존재하지 않습니다: {file_path}")
```

#### 2. 문서 처리 레벨
```python
try:
    content = self.doc_processor.extract_text(file_path)
    if not content.strip():
        logger.warning(f"빈 문서 건너뛰기: {file_path}")
        continue
except Exception as e:
    logger.error(f"문서 처리 실패 {file_path}: {e}")
```

#### 3. 임베딩 레벨
```python
try:
    embedding = self.model.encode(content, normalize_embeddings=True)
except Exception as e:
    logger.error(f"임베딩 생성 실패: {e}")
    raise
```

#### 4. 벡터 데이터베이스 레벨
```python
try:
    self.client.upsert(collection_name=self.collection_name, points=points)
except Exception as e:
    logger.error(f"벡터 저장 실패: {e}")
    raise
```

### 로깅 전략

#### 로그 레벨별 사용
- **INFO**: 일반적인 진행 상황
- **WARNING**: 빈 문서, 인코딩 문제 등
- **ERROR**: 처리 실패, 시스템 오류
- **DEBUG**: 상세한 디버깅 정보

#### 구조화된 로깅
```python
logger.info(f"총 {len(document_files)}개의 문서 파일을 발견했습니다.")
logger.info(f"{len(points)}개의 문서가 벡터 스토어에 추가되었습니다.")
```

---

## 보안 고려사항

### 1. 파일 접근 보안
```python
# 경로 검증
file_path = Path(file_path).resolve()
if not file_path.exists():
    raise FileNotFoundError(f"파일이 존재하지 않습니다: {file_path}")
```

### 2. 메모리 보안
```python
# 민감한 데이터 메모리에서 제거
del content
del embedding
```

### 3. 네트워크 보안
```python
# Qdrant 연결 보안
client = QdrantClient(
    host=host,
    port=port,
    # https=True,  # SSL/TLS 적용 가능
    # api_key="your-api-key"  # 인증 적용 가능
)
```

### 4. 데이터 암호화
```python
# 향후 확장 가능한 구조
class EncryptedVectorStore(VectorStore):
    def __init__(self, encryption_key: str):
        self.encryption_key = encryption_key
        super().__init__()
    
    def _encrypt_content(self, content: str) -> str:
        # AES 암호화 구현
        pass
```

---

## 확장성 및 유지보수성

### 1. 모듈화 설계
```
embed_docs/
├── main.py                 # 메인 로직
├── document_processor.py   # 문서 처리
├── vector_store.py        # 벡터 데이터베이스
├── example.py             # 예제
└── utils/                 # 향후 확장
    ├── __init__.py
    ├── text_preprocessor.py
    ├── embedding_models.py
    └── database_adapters.py
```

### 2. 플러그인 아키텍처
```python
class DocumentProcessorPlugin:
    def can_process(self, file_path: Path) -> bool:
        pass
    
    def extract_text(self, file_path: Path) -> str:
        pass

class PluginManager:
    def __init__(self):
        self.plugins = []
    
    def register_plugin(self, plugin: DocumentProcessorPlugin):
        self.plugins.append(plugin)
    
    def get_processor(self, file_path: Path) -> DocumentProcessorPlugin:
        for plugin in self.plugins:
            if plugin.can_process(file_path):
                return plugin
        raise ValueError(f"지원되지 않는 파일 형식: {file_path.suffix}")
```

### 3. 설정 관리
```python
# config.yaml
embedding:
  model: "BAAI/bge-m3"
  batch_size: 32
  normalize: true

vector_store:
  host: "localhost"
  port: 6333
  collection: "documents"

document_processing:
  max_file_size: 100MB
  supported_extensions: [".pdf", ".docx", ".txt", ".xlsx"]
```

### 4. 테스트 구조
```python
# tests/
├── test_document_processor.py
├── test_vector_store.py
├── test_main.py
└── fixtures/
    ├── sample.pdf
    ├── sample.docx
    └── sample.txt
```

---

## 성능 벤치마크

### 처리 속도 (예상)
- **PDF (1MB)**: ~2-3초
- **DOCX (1MB)**: ~1-2초
- **TXT (1MB)**: ~0.5초
- **Excel (1MB)**: ~2-3초

### 메모리 사용량
- **BGE-M3 모델**: ~2GB
- **벡터 저장**: 문서당 ~4KB (1024차원 × 4바이트)
- **배치 처리**: 배치 크기 × 문서 크기

### 확장성
- **수평 확장**: Qdrant 클러스터링
- **수직 확장**: 더 큰 배치 크기, 더 많은 메모리
- **분산 처리**: 멀티프로세싱, 멀티스레딩

---

## 결론

이 문서 유사도 검출 프로그램은 다음과 같은 기술적 특징을 가지고 있습니다:

1. **모듈화된 아키텍처**: 각 컴포넌트가 독립적으로 동작하며 확장 가능
2. **고성능 임베딩**: BGE-M3 모델을 통한 정확한 벡터화
3. **효율적인 검색**: Qdrant를 통한 빠른 유사도 검색
4. **견고한 에러 처리**: 각 단계별 예외 상황 처리
5. **확장 가능한 설계**: 새로운 문서 형식과 기능 추가 용이

이러한 설계를 통해 대용량 문서 처리와 실시간 유사도 검색이 가능한 안정적인 시스템을 구축했습니다. 