import os
import json
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
import logging

from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import numpy as np
from tqdm import tqdm
from functools import lru_cache

from document_processor import DocumentProcessor
from vector_store import VectorStore

# 로깅 설정
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DocumentSimilarityDetector:
    """문서 유사도 검출기"""
    
    def __init__(self, model_name: str = "BAAI/bge-m3", collection_name: str = "documents"):
        """
        Args:
            model_name: 사용할 임베딩 모델명
            collection_name: Qdrant 컬렉션명
        """
        self.model_name = model_name
        self.collection_name = collection_name
        
        # 모델 로드
        logger.info(f"임베딩 모델 로딩 중: {model_name}")
        self.model = SentenceTransformer(model_name)
        
        # 벡터 스토어 초기화
        self.vector_store = VectorStore(collection_name)
        self.doc_processor = DocumentProcessor()
        
    def embed_documents(self, documents_dir: str, batch_size: int = 32) -> None:
        """문서들을 임베딩하여 벡터 데이터베이스에 저장"""
        documents_dir = Path(documents_dir)
        if not documents_dir.exists():
            raise ValueError(f"문서 디렉토리가 존재하지 않습니다: {documents_dir}")
            
        # 지원되는 파일 확장자
        supported_extensions = {'.pdf', '.docx', '.txt', '.xlsx', '.xls'}
        
        # 문서 파일들 수집
        document_files = []
        for ext in supported_extensions:
            document_files.extend(documents_dir.glob(f"**/*{ext}"))
            
        if not document_files:
            logger.warning(f"지원되는 문서 파일을 찾을 수 없습니다: {supported_extensions}")
            return
            
        logger.info(f"총 {len(document_files)}개의 문서 파일을 발견했습니다.")
        
        # 문서들을 배치로 처리
        for i in tqdm(range(0, len(document_files), batch_size), desc="문서 임베딩 중"):
            batch_files = document_files[i:i + batch_size]
            self._process_batch(batch_files)
            
        logger.info("모든 문서 임베딩이 완료되었습니다.")
        
    def _process_batch(self, files: List[Path]) -> None:
        """배치 단위로 문서 처리"""
        documents = []
        embeddings = []
        
        for file_path in files:
            try:
                # 문서 내용 추출
                content = self.doc_processor.extract_text(file_path)
                if not content.strip():
                    logger.warning(f"빈 문서 건너뛰기: {file_path}")
                    continue
                    
                # 임베딩 생성
                embedding = self.model.encode(content, normalize_embeddings=True)
                
                # 처리 통계 정보 가져오기
                processing_stats = self.doc_processor.get_processing_stats(file_path)
                
                # 메타데이터 준비 (개선된 전처리 통계 포함)
                metadata = {
                    "filename": file_path.name,
                    "filepath": str(file_path),
                    "file_size": file_path.stat().st_size,
                    "content_length": len(content),
                    "processing_stats": processing_stats
                }
                
                documents.append({
                    "id": str(file_path),
                    "content": content,
                    "metadata": metadata
                })
                embeddings.append(embedding)
                
            except Exception as e:
                logger.error(f"문서 처리 실패 {file_path}: {e}")
                
        if documents:
            # 벡터 스토어에 저장
            self.vector_store.add_documents(documents, embeddings)
            
    def find_similar_documents(self, query_file: str, top_k: int = 5) -> List[Dict[str, Any]]:
        """입력된 문서와 유사한 문서들을 검색"""
        query_path = Path(query_file)
        if not query_path.exists():
            raise ValueError(f"쿼리 파일이 존재하지 않습니다: {query_file}")
            
        # 쿼리 문서 내용 추출
        query_content = self.doc_processor.extract_text(query_path)
        if not query_content.strip():
            raise ValueError("쿼리 문서가 비어있습니다.")
            
        # 쿼리 임베딩 생성
        query_embedding = self.model.encode(query_content, normalize_embeddings=True)
        
        # 유사한 문서 검색
        similar_docs = self.vector_store.search(query_embedding, top_k=top_k)
        
        return similar_docs
        
    def list_stored_documents(self) -> List[Dict[str, Any]]:
        """저장된 문서 목록 조회"""
        return self.vector_store.list_documents()
        
    def delete_document(self, document_id: str) -> bool:
        """특정 문서 삭제"""
        return self.vector_store.delete_document(document_id)

class SmartDocumentChunker:
    def __init__(self, max_tokens=8000, overlap_tokens=200):
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.tokenizer = SentenceTransformer("BAAI/bge-m3").tokenizer
    
    def smart_chunk_document(self, text: str) -> List[Dict]:
        """문서를 의미 단위로 스마트 청킹"""
        # 1. 토큰화
        tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        # 2. 문장 경계 기반 청킹
        chunks = []
        current_chunk_tokens = []
        
        # 문장 단위로 분할하여 토큰 수 확인
        sentences = self._split_into_sentences(text)
        
        for sentence in sentences:
            sentence_tokens = self.tokenizer.encode(sentence, add_special_tokens=False)
            
            # 현재 청크에 추가해도 제한을 넘지 않는 경우
            if len(current_chunk_tokens) + len(sentence_tokens) <= self.max_tokens:
                current_chunk_tokens.extend(sentence_tokens)
            else:
                # 현재 청크 완성
                if current_chunk_tokens:
                    chunk_text = self.tokenizer.decode(current_chunk_tokens)
                    chunks.append({
                        'text': chunk_text,
                        'token_count': len(current_chunk_tokens),
                        'chunk_index': len(chunks)
                    })
                
                # 새 청크 시작 (오버랩 고려)
                overlap_start = max(0, len(current_chunk_tokens) - self.overlap_tokens)
                current_chunk_tokens = current_chunk_tokens[overlap_start:] + sentence_tokens
        
        # 마지막 청크 처리
        if current_chunk_tokens:
            chunk_text = self.tokenizer.decode(current_chunk_tokens)
            chunks.append({
                'text': chunk_text,
                'token_count': len(current_chunk_tokens),
                'chunk_index': len(chunks)
            })
        
        return chunks
    
    def _split_into_sentences(self, text: str) -> List[str]:
        """문장 단위 분할 (한국어/영어 고려)"""
        import re
        # 한국어, 영어 문장 부호로 분할
        sentences = re.split(r'[.!?。！？]\s+', text)
        return [s.strip() for s in sentences if s.strip()]

class StructuredDocumentComparator:
    def __init__(self):
        self.model = SentenceTransformer("BAAI/bge-m3")
        self.chunker = SmartDocumentChunker()
    
    def compare_documents_structurally(self, query_file: str, stored_docs: List[str]) -> List[Dict]:
        """구조적 문서 비교"""
        
        # 1. 쿼리 문서 청킹
        query_text = self._extract_text(query_file)
        query_chunks = self.chunker.smart_chunk_document(query_text)
        query_embeddings = self._embed_chunks(query_chunks)
        
        results = []
        
        for stored_doc in stored_docs:
            # 2. 저장된 문서 청킹 및 임베딩
            stored_text = self._extract_text(stored_doc)
            stored_chunks = self.chunker.smart_chunk_document(stored_text)
            stored_embeddings = self._embed_chunks(stored_chunks)
            
            # 3. 구조적 비교 수행
            similarity_result = self._structural_similarity(
                query_embeddings, stored_embeddings, 
                query_chunks, stored_chunks
            )
            
            results.append({
                'document': stored_doc,
                'overall_similarity': similarity_result['overall_similarity'],
                'chunk_similarities': similarity_result['chunk_similarities'],
                'structure_match': similarity_result['structure_match'],
                'details': similarity_result
            })
        
        # 4. 결과 정렬
        results.sort(key=lambda x: x['overall_similarity'], reverse=True)
        return results
    
    def _structural_similarity(self, query_embs, stored_embs, query_chunks, stored_chunks):
        """구조적 유사도 계산"""
        
        chunk_similarities = []
        
        # 각 쿼리 청크별로 최적 매칭 찾기
        for i, query_emb in enumerate(query_embs):
            best_match_score = 0
            best_match_idx = -1
            
            # 저장된 문서의 모든 청크와 비교
            for j, stored_emb in enumerate(stored_embs):
                similarity = cosine_similarity(
                    query_emb.reshape(1, -1), 
                    stored_emb.reshape(1, -1)
                )[0][0]
                
                if similarity > best_match_score:
                    best_match_score = similarity
                    best_match_idx = j
            
            chunk_similarities.append({
                'query_chunk_idx': i,
                'best_match_stored_idx': best_match_idx,
                'similarity_score': best_match_score,
                'query_content_preview': query_chunks[i]['text'][:100] + "...",
                'matched_content_preview': stored_chunks[best_match_idx]['text'][:100] + "..." if best_match_idx >= 0 else ""
            })
        
        # 전체 유사도 계산 전략들
        overall_similarities = self._calculate_overall_similarity(chunk_similarities)
        
        return {
            'chunk_similarities': chunk_similarities,
            'overall_similarity': overall_similarities['weighted_average'],
            'structure_match': self._analyze_structure_match(chunk_similarities),
            'similarity_strategies': overall_similarities
        }
    
    def _calculate_overall_similarity(self, chunk_similarities):
        """다양한 전체 유사도 계산 방법"""
        scores = [cs['similarity_score'] for cs in chunk_similarities]
        
        return {
            'simple_average': sum(scores) / len(scores),
            'weighted_average': self._weighted_average(scores),
            'max_score': max(scores),
            'min_score': min(scores),
            'top_3_average': sum(sorted(scores, reverse=True)[:3]) / min(3, len(scores)),
            'harmonic_mean': len(scores) / sum(1/s if s > 0 else float('inf') for s in scores)
        }
    
    def _weighted_average(self, scores):
        """위치 기반 가중 평균"""
        weights = []
        for i in range(len(scores)):
            if i == 0:  # 첫 번째 청크 (서론)
                weight = 1.5
            elif i == len(scores) - 1:  # 마지막 청크 (결론)
                weight = 1.3
            elif i < len(scores) * 0.3:  # 초반부
                weight = 1.2
            else:  # 중반부
                weight = 1.0
            weights.append(weight)
        
        weighted_sum = sum(score * weight for score, weight in zip(scores, weights))
        total_weight = sum(weights)
        
        return weighted_sum / total_weight
    
    def _analyze_structure_match(self, chunk_similarities):
        """문서 구조 매칭 분석"""
        # 순차적 매칭 정도 확인
        sequential_matches = 0
        for i, cs in enumerate(chunk_similarities[:-1]):
            next_cs = chunk_similarities[i + 1]
            if (next_cs['best_match_stored_idx'] > cs['best_match_stored_idx'] and 
                next_cs['best_match_stored_idx'] - cs['best_match_stored_idx'] <= 2):
                sequential_matches += 1
        
        structure_score = sequential_matches / max(1, len(chunk_similarities) - 1)
        
        return {
            'sequential_match_ratio': structure_score,
            'is_structurally_similar': structure_score > 0.5,
            'total_chunks_query': len(chunk_similarities),
            'sequential_matches': sequential_matches
        }

class DocumentSimilarityJudge:
    def __init__(self, similarity_threshold=0.7, structure_threshold=0.5):
        self.similarity_threshold = similarity_threshold
        self.structure_threshold = structure_threshold
    
    def is_similar_document(self, comparison_result):
        """문서 유사성 종합 판단"""
        
        # 1. 기본 유사도 체크
        overall_sim = comparison_result['overall_similarity']
        
        # 2. 구조적 유사성 체크
        structure_match = comparison_result['structure_match']
        
        # 3. 청크별 유사도 분포 분석
        chunk_scores = [cs['similarity_score'] for cs in comparison_result['chunk_similarities']]
        high_similarity_chunks = sum(1 for score in chunk_scores if score > 0.8)
        high_similarity_ratio = high_similarity_chunks / len(chunk_scores)
        
        # 4. 종합 판단
        decision_factors = {
            'overall_similarity_pass': overall_sim > self.similarity_threshold,
            'structure_similarity_pass': structure_match['sequential_match_ratio'] > self.structure_threshold,
            'high_quality_chunks_pass': high_similarity_ratio > 0.3,
            'no_low_scores': min(chunk_scores) > 0.3  # 너무 낮은 점수 청크 없음
        }
        
        # 최종 판단: 4개 조건 중 3개 이상 만족
        passed_conditions = sum(decision_factors.values())
        is_similar = passed_conditions >= 3
        
        return {
            'is_similar': is_similar,
            'confidence_score': passed_conditions / 4,
            'decision_factors': decision_factors,
            'summary': {
                'overall_similarity': overall_sim,
                'structure_match_ratio': structure_match['sequential_match_ratio'],
                'high_quality_chunk_ratio': high_similarity_ratio,
                'min_chunk_score': min(chunk_scores),
                'max_chunk_score': max(chunk_scores)
            }
        }

def main():
    parser = argparse.ArgumentParser(description="문서 유사도 검출 프로그램")
    parser.add_argument("--mode", choices=["embed", "search", "list"], required=True,
                       help="실행 모드: embed(임베딩), search(검색), list(목록)")
    parser.add_argument("--documents-dir", type=str, help="문서 디렉토리 경로 (embed 모드에서 사용)")
    parser.add_argument("--query-file", type=str, help="검색할 문서 파일 경로 (search 모드에서 사용)")
    parser.add_argument("--top-k", type=int, default=5, help="검색 결과 개수 (기본값: 5)")
    parser.add_argument("--model", type=str, default="BAAI/bge-m3", help="임베딩 모델명")
    parser.add_argument("--collection", type=str, default="documents", help="Qdrant 컬렉션명")
    
    args = parser.parse_args()
    
    # 문서 유사도 검출기 초기화
    detector = DocumentSimilarityDetector(model_name=args.model, collection_name=args.collection)
    
    if args.mode == "embed":
        if not args.documents_dir:
            parser.error("embed 모드에서는 --documents-dir가 필요합니다.")
        detector.embed_documents(args.documents_dir)
        
    elif args.mode == "search":
        if not args.query_file:
            parser.error("search 모드에서는 --query-file이 필요합니다.")
        similar_docs = detector.find_similar_documents(args.query_file, args.top_k)
        
        print(f"\n'{args.query_file}'와 유사한 문서들:")
        print("=" * 80)
        for i, doc in enumerate(similar_docs, 1):
            print(f"{i}. 파일명: {doc['metadata']['filename']}")
            print(f"   경로: {doc['metadata']['filepath']}")
            print(f"   유사도 점수: {doc['score']:.4f}")
            print(f"   파일 크기: {doc['metadata']['file_size']:,} bytes ({doc['metadata']['file_size']/1024/1024:.2f} MB)")
            print(f"   내용 길이: {doc['metadata']['content_length']:,} characters")
            
            # 처리 통계 정보 표시
            if 'processing_stats' in doc['metadata']:
                stats = doc['metadata']['processing_stats']
                if stats:
                    print(f"   처리 통계:")
                    print(f"     - 원본 텍스트: {stats.get('raw_text_length', 0):,}자")
                    print(f"     - 처리 후 텍스트: {stats.get('processed_text_length', 0):,}자")
                    print(f"     - 자르기 비율: {stats.get('truncation_ratio', 0):.2%}")
                    print(f"     - 예상 페이지 수: {stats.get('estimated_pages', 0):,}페이지")
            
            print("-" * 40)
            
    elif args.mode == "list":
        documents = detector.list_stored_documents()
        print(f"\n저장된 문서 목록 (총 {len(documents)}개):")
        print("=" * 80)
        for i, doc in enumerate(documents, 1):
            print(f"{i}. {doc['metadata']['filename']}")
            print(f"   경로: {doc['metadata']['filepath']}")
            print(f"   크기: {doc['metadata']['file_size']:,} bytes")
            print("-" * 40)

if __name__ == "__main__":
    main()
