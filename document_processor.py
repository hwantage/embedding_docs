import PyPDF2
from docx import Document
import pandas as pd
from pathlib import Path
from typing import Optional, List, Dict, Any
import logging
import re
from functools import lru_cache
try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    SentenceTransformer = None

logger = logging.getLogger(__name__)

class DocumentProcessor:
    """다양한 문서 형식을 처리하는 클래스 (BGE-M3 토큰 제한 고려)"""
    
    def __init__(self, model_name: str = "BAAI/bge-m3"):
        self.supported_extensions = {
            '.pdf': self._extract_pdf_text,
            '.docx': self._extract_docx_text,
            '.txt': self._extract_txt_text,
            '.xlsx': self._extract_excel_text,
            '.xls': self._extract_excel_text
        }
        
        # BGE-M3 토큰 제한 고려한 청킹 설정
        self.max_tokens = 8000  # BGE-M3 최대 8192 토큰, 여유분 고려
        self.overlap_tokens = 200  # 청크 간 오버랩
        self.min_chunk_tokens = 100  # 최소 청크 크기
        
        # 토크나이저 초기화
        self.tokenizer = None
        self.model_name = model_name
        self._init_tokenizer()
        
        # 레거시 호환성을 위한 길이 제한 (더 이상 사용되지 않음)
        self.length_limits = {
            'small': 1000,     # 토큰 기준으로 변경
            'medium': 2000,
            'large': 4000,
            'xlarge': 8000
        }
    
    def _init_tokenizer(self):
        """토크나이저 초기화"""
        try:
            if SentenceTransformer is None:
                logger.warning("sentence-transformers가 설치되지 않았습니다. 문자 기반 청킹을 사용합니다.")
                return
            
            # 모델 로드 (토크나이저만 필요)
            model = SentenceTransformer(self.model_name)
            self.tokenizer = model.tokenizer
            logger.info(f"토크나이저 초기화 완료: {self.model_name}")
        except Exception as e:
            logger.warning(f"토크나이저 초기화 실패: {e}. 문자 기반 청킹을 사용합니다.")
            self.tokenizer = None
    
    def extract_text(self, file_path: Path) -> str:
        """파일에서 텍스트 추출 (기본 전처리만 적용)"""
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"파일이 존재하지 않습니다: {file_path}")
        
        extension = file_path.suffix.lower()
        
        if extension not in self.supported_extensions:
            raise ValueError(f"지원되지 않는 파일 형식입니다: {extension}")
        
        try:
            # 1. 텍스트 추출
            extractor = self.supported_extensions[extension]
            raw_text = extractor(file_path)
            
            if not raw_text or not raw_text.strip():
                logger.warning(f"추출된 텍스트가 비어있습니다: {file_path}")
                return ""
            
            # 2. 기본 전처리만 적용 (청킹은 별도 메서드에서)
            processed_text = self._basic_preprocess(raw_text)
            
            logger.info(f"텍스트 추출 완료: {file_path.name} "
                       f"(원본: {len(raw_text):,}자 → 전처리: {len(processed_text):,}자)")
            
            return processed_text
            
        except Exception as e:
            logger.error(f"텍스트 추출 실패 {file_path}: {e}")
            raise
    
    def extract_and_chunk_text(self, file_path: Path) -> List[Dict[str, Any]]:
        """파일에서 텍스트 추출 후 청킹 수행"""
        # 1. 텍스트 추출
        text = self.extract_text(file_path)
        
        if not text.strip():
            return []
        
        # 2. 스마트 청킹
        chunks = self.smart_chunk_document(text)
        
        logger.info(f"청킹 완료: {file_path.name} - {len(chunks)}개 청크 생성")
        
        return chunks
    
    def smart_chunk_document(self, text: str) -> List[Dict[str, Any]]:
        """문서를 의미 단위로 스마트 청킹"""
        if self.tokenizer is not None:
            return self._token_based_chunking(text)
        else:
            return self._character_based_chunking(text)
    
    def _token_based_chunking(self, text: str) -> List[Dict[str, Any]]:
        """토큰 기반 청킹 (BGE-M3 토크나이저 사용)"""
        try:
            # 1. 전체 텍스트 토큰화
            tokens = self.tokenizer.encode(text, add_special_tokens=False)
            
            if len(tokens) <= self.max_tokens:
                # 단일 청크로 처리 가능
                return [{
                    'text': text,
                    'token_count': len(tokens),
                    'chunk_index': 0,
                    'total_chunks': 1,
                    'start_token': 0,
                    'end_token': len(tokens)
                }]
            
            # 2. 문장 단위로 분할하여 청킹
            sentences = self._split_into_sentences(text)
            chunks = []
            current_chunk_tokens = []
            current_chunk_sentences = []
            
            for sentence in sentences:
                sentence_tokens = self.tokenizer.encode(sentence, add_special_tokens=False)
                
                # 현재 청크에 추가해도 제한을 넘지 않는 경우
                if len(current_chunk_tokens) + len(sentence_tokens) <= self.max_tokens:
                    current_chunk_tokens.extend(sentence_tokens)
                    current_chunk_sentences.append(sentence)
                else:
                    # 현재 청크 완성
                    if current_chunk_tokens:
                        chunk_text = ' '.join(current_chunk_sentences)
                        chunks.append({
                            'text': chunk_text.strip(),
                            'token_count': len(current_chunk_tokens),
                            'chunk_index': len(chunks),
                            'sentence_count': len(current_chunk_sentences)
                        })
                    
                    # 새 청크 시작 (오버랩 고려)
                    overlap_tokens = current_chunk_tokens[-self.overlap_tokens:] if len(current_chunk_tokens) > self.overlap_tokens else []
                    overlap_text = self.tokenizer.decode(overlap_tokens, skip_special_tokens=True) if overlap_tokens else ""
                    
                    current_chunk_tokens = overlap_tokens + sentence_tokens
                    current_chunk_sentences = [overlap_text, sentence] if overlap_text else [sentence]
            
            # 마지막 청크 처리
            if current_chunk_tokens:
                chunk_text = ' '.join(current_chunk_sentences)
                chunks.append({
                    'text': chunk_text.strip(),
                    'token_count': len(current_chunk_tokens),
                    'chunk_index': len(chunks),
                    'sentence_count': len(current_chunk_sentences)
                })
            
            # 총 청크 수 정보 추가
            for chunk in chunks:
                chunk['total_chunks'] = len(chunks)
            
            logger.info(f"토큰 기반 청킹 완료: {len(chunks)}개 청크, 평균 {sum(c['token_count'] for c in chunks) / len(chunks):.0f} 토큰/청크")
            
            return chunks
            
        except Exception as e:
            logger.error(f"토큰 기반 청킹 실패: {e}. 문자 기반 청킹으로 대체합니다.")
            return self._character_based_chunking(text)
    
    def _character_based_chunking(self, text: str, max_chars: int = 6000) -> List[Dict[str, Any]]:
        """문자 기반 청킹 (토크나이저 없을 때 사용)"""
        if len(text) <= max_chars:
            return [{
                'text': text,
                'token_count': len(text) // 3,  # 대략적인 토큰 수 추정
                'chunk_index': 0,
                'total_chunks': 1,
                'char_count': len(text)
            }]
        
        sentences = self._split_into_sentences(text)
        chunks = []
        current_chunk = ""
        current_sentences = []
        overlap_chars = 500
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= max_chars:
                current_chunk += sentence + " "
                current_sentences.append(sentence)
            else:
                # 현재 청크 완성
                if current_chunk:
                    chunks.append({
                        'text': current_chunk.strip(),
                        'token_count': len(current_chunk) // 3,  # 추정
                        'chunk_index': len(chunks),
                        'char_count': len(current_chunk),
                        'sentence_count': len(current_sentences)
                    })
                
                # 새 청크 시작 (오버랩 고려)
                overlap_text = current_chunk[-overlap_chars:] if len(current_chunk) > overlap_chars else ""
                current_chunk = overlap_text + sentence + " "
                current_sentences = [sentence]
        
        # 마지막 청크 처리
        if current_chunk:
            chunks.append({
                'text': current_chunk.strip(),
                'token_count': len(current_chunk) // 3,
                'chunk_index': len(chunks),
                'char_count': len(current_chunk),
                'sentence_count': len(current_sentences)
            })
        
        # 총 청크 수 정보 추가
        for chunk in chunks:
            chunk['total_chunks'] = len(chunks)
        
        logger.info(f"문자 기반 청킹 완료: {len(chunks)}개 청크, 평균 {sum(c['char_count'] for c in chunks) / len(chunks):.0f} 문자/청크")
        
        return chunks
    
    def _basic_preprocess(self, text: str) -> str:
        """
        기본 텍스트 전처리 (청킹 전에 적용)
        
        Args:
            text: 원본 텍스트
        """
        # 1. 불필요한 공백만 정리 (단어 경계 보존)
        text = self._clean_whitespace_preserve_structure(text)
        
        # 2. 특수문자 정리 (한글, 영문, 숫자, 기본 문장부호 보존)
        text = self._clean_special_chars(text)
        
        # 3. 중복 줄바꿈 정리
        text = self._clean_line_breaks(text)
        
        return text.strip()
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """문장 단위 분할 (한국어/영어 고려)"""
        # 한국어, 영어 문장 부호로 분할
        sentences = re.split(r'(?<=[.!?。！？])\s+', text)
        
        # 빈 문장 제거 및 정리
        cleaned_sentences = []
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence and len(sentence) > 10:  # 너무 짧은 문장 제외
                cleaned_sentences.append(sentence)
        
        return cleaned_sentences
    
    @lru_cache(maxsize=1000)
    def _cached_tokenize(self, text_hash: str, text: str) -> int:
        """토큰 수 계산 결과 캐싱"""
        if self.tokenizer is not None:
            return len(self.tokenizer.encode(text, add_special_tokens=False))
        else:
            return len(text) // 3  # 대략적인 추정
    
    def get_token_count(self, text: str) -> int:
        """텍스트의 토큰 수 계산"""
        text_hash = str(hash(text))
        return self._cached_tokenize(text_hash, text)
    
    def validate_chunk_size(self, text: str) -> bool:
        """청크가 토큰 제한 내에 있는지 확인"""
        token_count = self.get_token_count(text)
        return token_count <= self.max_tokens
    
    def get_optimal_chunk_size(self, total_tokens: int) -> int:
        """전체 토큰 수에 따른 최적 청크 수 계산"""
        if total_tokens <= self.max_tokens:
            return 1
        
        # 오버랩을 고려한 청크 수 계산
        effective_chunk_size = self.max_tokens - self.overlap_tokens
        num_chunks = (total_tokens + effective_chunk_size - 1) // effective_chunk_size
        
        return max(1, num_chunks)
    
    def _clean_whitespace_preserve_structure(self, text: str) -> str:
        """
        구조를 보존하면서 공백 정리
        """
        # 1. 연속된 공백을 단일 공백으로 변환 (단어 경계 보존)
        text = re.sub(r'[ \t]+', ' ', text)
        
        # 2. 줄바꿈 정리 (단락 구분 보존)
        text = re.sub(r'\n\s*\n\s*\n+', '\n\n', text)  # 3개 이상 줄바꿈을 2개로
        
        # 3. 문장 시작 부분의 불필요한 공백 제거
        text = re.sub(r'\n\s+', '\n', text)
        
        # 4. 문장 끝 부분의 불필요한 공백 제거
        text = re.sub(r'\s+\n', '\n', text)
        
        return text
    
    def _clean_special_chars(self, text: str) -> str:
        """
        특수문자 정리 (한글, 영문, 숫자, 기본 문장부호 보존)
        """
        # 보존할 문자 패턴
        # 한글, 영문, 숫자, 기본 문장부호, 공백, 줄바꿈
        preserved_pattern = r'[가-힣a-zA-Z0-9\s\n.,!?;:()\[\]{}""''\-_+=@#$%&*/\|<>~`]'
        
        # 보존할 문자만 남기고 나머지 제거
        cleaned_text = ""
        for char in text:
            if re.match(preserved_pattern, char):
                cleaned_text += char
            else:
                # 일부 특수문자는 공백으로 대체
                if char in ['\t', '\r', '\f', '\v']:
                    cleaned_text += ' '
        
        return cleaned_text
    
    def _clean_line_breaks(self, text: str) -> str:
        """
        중복 줄바꿈 정리
        """
        # 연속된 줄바꿈을 2개로 제한
        text = re.sub(r'\n{3,}', '\n\n', text)
        
        # 줄바꿈 앞뒤 공백 제거
        text = re.sub(r'[ \t]+\n', '\n', text)
        text = re.sub(r'\n[ \t]+', '\n', text)
        
        return text

    def _extract_pdf_text(self, file_path: Path) -> str:
        """PDF 파일에서 텍스트 추출"""
        text = ""
        
        try:
            with open(file_path, 'rb') as file:
                pdf_reader = PyPDF2.PdfReader(file)
                
                for page_num in range(len(pdf_reader.pages)):
                    page = pdf_reader.pages[page_num]
                    page_text = page.extract_text()
                    if page_text:
                        text += page_text + "\n"
                        
        except Exception as e:
            logger.error(f"PDF 텍스트 추출 실패 {file_path}: {e}")
            raise
            
        return text
    
    def _extract_docx_text(self, file_path: Path) -> str:
        """DOCX 파일에서 텍스트 추출"""
        text = ""
        
        try:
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
                    
        except Exception as e:
            logger.error(f"DOCX 텍스트 추출 실패 {file_path}: {e}")
            raise
            
        return text
    
    def _extract_txt_text(self, file_path: Path) -> str:
        """TXT 파일에서 텍스트 추출"""
        try:
            # 다양한 인코딩 시도
            encodings = ['utf-8', 'cp949', 'euc-kr', 'latin-1']
            
            for encoding in encodings:
                try:
                    with open(file_path, 'r', encoding=encoding) as file:
                        return file.read()
                except UnicodeDecodeError:
                    continue
                    
            raise ValueError(f"지원되는 인코딩으로 파일을 읽을 수 없습니다: {file_path}")
            
        except Exception as e:
            logger.error(f"TXT 텍스트 추출 실패 {file_path}: {e}")
            raise
    
    def _extract_excel_text(self, file_path: Path) -> str:
        """Excel 파일에서 텍스트 추출"""
        text = ""
        
        try:
            # 모든 시트 읽기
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
                
                text += "\n"
                
        except Exception as e:
            logger.error(f"Excel 텍스트 추출 실패 {file_path}: {e}")
            raise
            
        return text
    
    def get_supported_extensions(self) -> set:
        """지원되는 파일 확장자 반환"""
        return set(self.supported_extensions.keys())
    
    def is_supported(self, file_path: Path) -> bool:
        """파일이 지원되는 형식인지 확인"""
        return file_path.suffix.lower() in self.supported_extensions
    
    def get_processing_stats(self, file_path: Path) -> dict:
        """문서 처리 통계 정보 반환 (청킹 정보 포함)"""
        try:
            file_size = file_path.stat().st_size
            raw_text = self.supported_extensions[file_path.suffix.lower()](file_path)
            processed_text = self._basic_preprocess(raw_text)
            chunks = self.smart_chunk_document(processed_text)
            
            # 토큰 통계
            total_tokens = sum(chunk['token_count'] for chunk in chunks)
            avg_tokens_per_chunk = total_tokens / len(chunks) if chunks else 0
            
            # 청크 크기 분포
            chunk_sizes = [chunk['token_count'] for chunk in chunks]
            min_chunk_size = min(chunk_sizes) if chunk_sizes else 0
            max_chunk_size = max(chunk_sizes) if chunk_sizes else 0
            
            return {
                'file_size_bytes': file_size,
                'file_size_mb': file_size / (1024 * 1024),
                'raw_text_length': len(raw_text),
                'processed_text_length': len(processed_text),
                'total_chunks': len(chunks),
                'total_tokens': total_tokens,
                'avg_tokens_per_chunk': avg_tokens_per_chunk,
                'min_chunk_tokens': min_chunk_size,
                'max_chunk_tokens': max_chunk_size,
                'max_token_limit': self.max_tokens,
                'overlap_tokens': self.overlap_tokens,
                'processing_ratio': len(processed_text) / len(raw_text) if raw_text else 0,
                'estimated_pages': len(raw_text) // 2500,  # 평균 2500자/페이지
                'chunks_info': [
                    {
                        'chunk_index': chunk['chunk_index'],
                        'token_count': chunk['token_count'],
                        'text_preview': chunk['text'][:100] + '...' if len(chunk['text']) > 100 else chunk['text']
                    } for chunk in chunks[:5]  # 처음 5개 청크만
                ],
                'tokenizer_available': self.tokenizer is not None
            }
        except Exception as e:
            logger.error(f"처리 통계 생성 실패 {file_path}: {e}")
            return {}
    
    def get_chunk_quality_score(self, chunk: Dict[str, Any]) -> float:
        """청크의 품질 점수 계산"""
        text = chunk['text']
        token_count = chunk['token_count']
        
        # 기본 점수
        quality_score = 1.0
        
        # 토큰 수에 따른 점수 조정
        if token_count < self.min_chunk_tokens:
            quality_score *= 0.7  # 너무 짧은 청크
        elif token_count > self.max_tokens * 0.9:
            quality_score *= 0.8  # 거의 최대 크기
        
        # 문장 완성도 확인
        if not text.strip().endswith(('.', '!', '?', '。', '！', '？')):
            quality_score *= 0.9  # 문장이 완성되지 않음
        
        # 의미있는 내용 비율
        meaningful_chars = sum(1 for c in text if c.isalnum() or c in '.,!?。！？')
        if meaningful_chars / len(text) < 0.7:
            quality_score *= 0.8  # 의미없는 문자 비율이 높음
        
        return min(1.0, quality_score) 