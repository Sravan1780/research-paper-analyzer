"""
ML-Based Intelligent Research Assistant
A machine learning powered research assistant that analyzes academic papers 
and provides intelligent insights through natural language processing.
Final Year Project - Computer Science
"""

import streamlit as st
import requests
import json
import time
from typing import List, Dict, Optional, Any, Tuple
import logging
from dataclasses import dataclass, asdict
from urllib.parse import urlencode, quote
import os
from datetime import datetime
import re
import hashlib
from collections import defaultdict
import pickle
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.cluster import KMeans
import pandas as pd

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

@dataclass
class Paper:
    """Data class to represent an academic paper with ML features"""
    title: str
    authors: List[str]
    year: int
    abstract: str
    url: str
    doi: Optional[str] = None
    venue: Optional[str] = None
    citation_count: int = 0
    paper_id: Optional[str] = None
    pdf_url: Optional[str] = None
    tldr: Optional[str] = None
    fields_of_study: List[str] = None
    influential_citation_count: int = 0
    ml_relevance_score: float = 0.0
    ml_cluster: int = -1
    ml_summary_confidence: float = 0.0

class MLPaperProcessor:
    """Machine Learning component for paper analysis and clustering"""
    
    def __init__(self):
        self.vectorizer = TfidfVectorizer(
            max_features=1000, 
            stop_words='english',
            ngram_range=(1, 2)
        )
        self.paper_vectors = None
        self.papers_data = []
        self.clusters = None
    
    def process_papers(self, papers: List[Paper], query: str) -> List[Paper]:
        """Apply ML processing to papers for relevance scoring and clustering"""
        if not papers:
            return papers
        
        try:
            # Extract text features for ML processing
            paper_texts = []
            for paper in papers:
                # Combine title, abstract, and fields for feature extraction
                text = f"{paper.title} {paper.abstract}"
                if paper.fields_of_study:
                    text += " " + " ".join(paper.fields_of_study)
                paper_texts.append(text)
            
            # Add query to the corpus for similarity calculation
            paper_texts.append(query)
            
            # Vectorize papers using TF-IDF
            self.paper_vectors = self.vectorizer.fit_transform(paper_texts)
            
            # Calculate relevance scores using cosine similarity
            query_vector = self.paper_vectors[-1]  # Last vector is the query
            paper_vectors_only = self.paper_vectors[:-1]  # All except query
            
            similarities = cosine_similarity(paper_vectors_only, query_vector).flatten()
            
            # Apply clustering if we have enough papers
            if len(papers) > 3:
                n_clusters = min(3, len(papers))  # Max 3 clusters
                kmeans = KMeans(n_clusters=n_clusters, random_state=42)
                clusters = kmeans.fit_predict(paper_vectors_only)
            else:
                clusters = np.zeros(len(papers))
            
            # Update papers with ML-derived features
            for i, paper in enumerate(papers):
                paper.ml_relevance_score = float(similarities[i])
                paper.ml_cluster = int(clusters[i])
                
                # Calculate summary confidence based on multiple factors
                confidence_factors = [
                    similarities[i],  # Relevance to query
                    min(paper.citation_count / 100, 1.0),  # Citation count (normalized)
                    1.0 if paper.abstract and len(paper.abstract) > 100 else 0.5,  # Abstract quality
                    1.0 if paper.year >= 2015 else 0.7  # Recency factor
                ]
                paper.ml_summary_confidence = np.mean(confidence_factors)
            
            # Sort papers by ML relevance score
            papers.sort(key=lambda x: x.ml_relevance_score, reverse=True)
            
            self.papers_data = papers
            logger.info(f"ML processing complete: {len(papers)} papers processed and ranked")
            
            return papers
            
        except Exception as e:
            logger.error(f"Error in ML processing: {e}")
            # Return papers with default ML scores
            for paper in papers:
                paper.ml_relevance_score = 0.5
                paper.ml_cluster = 0
                paper.ml_summary_confidence = 0.5
            return papers
    
    def get_paper_clusters(self) -> Dict[int, List[Paper]]:
        """Group papers by ML clusters"""
        clusters = defaultdict(list)
        for paper in self.papers_data:
            clusters[paper.ml_cluster].append(paper)
        return dict(clusters)
    
    def find_similar_papers(self, paper_index: int, top_k: int = 3) -> List[Tuple[Paper, float]]:
        """Find similar papers using ML similarity"""
        if not self.paper_vectors or paper_index >= len(self.papers_data):
            return []
        
        try:
            target_vector = self.paper_vectors[paper_index:paper_index+1]
            similarities = cosine_similarity(self.paper_vectors[:-1], target_vector).flatten()
            
            # Get top-k similar papers (excluding the target paper itself)
            similar_indices = np.argsort(similarities)[::-1]
            similar_papers = []
            
            for idx in similar_indices:
                if idx != paper_index and len(similar_papers) < top_k:
                    similar_papers.append((self.papers_data[idx], similarities[idx]))
            
            return similar_papers
            
        except Exception as e:
            logger.error(f"Error finding similar papers: {e}")
            return []

class SemanticScholarAPI:
    """Handler for Semantic Scholar API interactions"""
    
    BASE_URL = "https://api.semanticscholar.org/graph/v1"
    
    def __init__(self, api_key: str = None):
        self.session = requests.Session()
        headers = {'User-Agent': 'MLResearchAssistant/1.0 (academic-research)'}
        if api_key:
            headers['X-API-KEY'] = api_key
        self.session.headers.update(headers)
        self.last_request_time = 0
        self.request_delay = 1.2  # Slightly longer delay for stability
    
    def _rate_limit(self):
        """Rate limiting to avoid API restrictions"""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        if time_since_last < self.request_delay:
            time.sleep(self.request_delay - time_since_last)
        self.last_request_time = time.time()
    
    def search_papers(self, query: str, limit: int = 10) -> List[Paper]:
        """Search for papers using Semantic Scholar API"""
        try:
            self._rate_limit()
            
            fields = "paperId,title,authors,year,abstract,url,citationCount,venue,externalIds,tldr,fieldsOfStudy,influentialCitationCount,openAccessPdf"
            clean_query = self._clean_query(query)
            
            params = {
                'query': clean_query,
                'limit': min(limit, 50),
                'fields': fields,
                'sort': 'citationCount:desc'
            }
            
            url = f"{self.BASE_URL}/paper/search"
            logger.info(f"Searching Semantic Scholar: {clean_query}")
            
            response = self.session.get(url, params=params, timeout=30)
            
            if response.status_code == 429:
                logger.warning("Rate limited, waiting...")
                time.sleep(10)
                response = self.session.get(url, params=params, timeout=30)
            
            response.raise_for_status()
            data = response.json()
            
            papers = []
            for paper_data in data.get('data', []):
                paper = self._parse_paper_data(paper_data)
                if paper and paper.abstract:
                    papers.append(paper)
            
            logger.info(f"Retrieved {len(papers)} papers from Semantic Scholar")
            return papers
            
        except Exception as e:
            logger.error(f"Semantic Scholar API error: {e}")
            return self._fallback_search(query, limit)
    
    def _clean_query(self, query: str) -> str:
        """Optimize query for academic search"""
        query = re.sub(r'\b(does|do|is|are|what|how|why|when|where|can|will|should)\b', '', query.lower())
        query = re.sub(r'[^\w\s-]', ' ', query)
        query = re.sub(r'\s+', ' ', query).strip()
        return query
    
    def _parse_paper_data(self, paper_data: Dict) -> Optional[Paper]:
        """Parse Semantic Scholar response into Paper object"""
        try:
            title = paper_data.get('title', '').strip()
            if not title:
                return None
            
            authors = [author.get('name') for author in paper_data.get('authors', []) if author.get('name')]
            year = paper_data.get('year') or 0
            abstract = paper_data.get('abstract', '').strip()
            
            if not abstract:
                return None
            
            url = paper_data.get('url', '')
            paper_id = paper_data.get('paperId', '')
            
            external_ids = paper_data.get('externalIds', {})
            doi = external_ids.get('DOI') if external_ids else None
            
            venue = paper_data.get('venue', {})
            venue_name = venue.get('name') if isinstance(venue, dict) else venue
            
            citation_count = paper_data.get('citationCount', 0)
            influential_citation_count = paper_data.get('influentialCitationCount', 0)
            
            tldr_data = paper_data.get('tldr')
            tldr = tldr_data.get('text') if tldr_data else None
            
            fields_of_study = []
            for field in paper_data.get('fieldsOfStudy', []):
                if isinstance(field, dict):
                    fields_of_study.append(field.get('name', ''))
                else:
                    fields_of_study.append(str(field))
            
            pdf_url = None
            open_access_pdf = paper_data.get('openAccessPdf')
            if open_access_pdf and open_access_pdf.get('url'):
                pdf_url = open_access_pdf['url']
            
            return Paper(
                title=title,
                authors=authors,
                year=year,
                abstract=abstract,
                url=url,
                doi=doi,
                venue=venue_name,
                citation_count=citation_count,
                paper_id=paper_id,
                pdf_url=pdf_url,
                tldr=tldr,
                fields_of_study=fields_of_study,
                influential_citation_count=influential_citation_count
            )
            
        except Exception as e:
            logger.error(f"Error parsing paper data: {e}")
            return None
    
    def _fallback_search(self, query: str, limit: int) -> List[Paper]:
        """Fallback search method"""
        logger.info("Using fallback search...")
        return []  # Implement OpenAlex fallback if needed

class MLSummarizationService:
    """ML-enhanced summarization service with confidence scoring"""
    
    def __init__(self):
        self.gemini_api_key = os.getenv('GEMINI_API_KEY')
    
    def set_gemini_api_key(self, api_key: str):
        """Set Gemini API key"""
        self.gemini_api_key = api_key
    
    def generate_ml_consensus(self, papers: List[Paper], research_question: str) -> Dict[str, Any]:
        """Generate ML-based consensus analysis"""
        if not papers:
            return {"consensus": "insufficient_data", "confidence": 0.0, "ml_insights": {}}
        
        try:
            # ML-based sentiment analysis
            positive_scores = []
            negative_scores = []
            
            for paper in papers:
                sentiment_score = self._ml_sentiment_analysis(paper, research_question)
                confidence_weight = paper.ml_summary_confidence
                
                if sentiment_score > 0.1:
                    positive_scores.append(sentiment_score * confidence_weight)
                elif sentiment_score < -0.1:
                    negative_scores.append(abs(sentiment_score) * confidence_weight)
            
            total_weighted_positive = sum(positive_scores)
            total_weighted_negative = sum(negative_scores)
            total_weight = total_weighted_positive + total_weighted_negative
            
            if total_weight > 0:
                positive_percentage = (total_weighted_positive / total_weight) * 100
            else:
                positive_percentage = 50.0  # Neutral
            
            # Determine consensus with ML confidence
            avg_confidence = np.mean([p.ml_summary_confidence for p in papers])
            
            if positive_percentage >= 70 and avg_confidence > 0.6:
                consensus = "strong_positive"
                confidence = avg_confidence
            elif positive_percentage >= 55 and avg_confidence > 0.5:
                consensus = "moderate_positive"
                confidence = avg_confidence
            elif positive_percentage <= 30 and avg_confidence > 0.6:
                consensus = "strong_negative"
                confidence = avg_confidence
            elif positive_percentage <= 45 and avg_confidence > 0.5:
                consensus = "moderate_negative"
                confidence = avg_confidence
            else:
                consensus = "mixed"
                confidence = avg_confidence
            
            # Additional ML insights
            ml_insights = {
                "avg_relevance_score": np.mean([p.ml_relevance_score for p in papers]),
                "high_confidence_papers": len([p for p in papers if p.ml_summary_confidence > 0.7]),
                "recent_papers_ratio": len([p for p in papers if p.year >= 2020]) / len(papers),
                "avg_citation_impact": np.mean([p.citation_count for p in papers])
            }
            
            explanation = self._generate_ml_explanation(papers, positive_percentage, avg_confidence)
            
            return {
                "consensus": consensus,
                "percentage": round(positive_percentage, 1),
                "confidence": round(confidence, 2),
                "total_papers": len(papers),
                "explanation": explanation,
                "ml_insights": ml_insights
            }
            
        except Exception as e:
            logger.error(f"Error in ML consensus generation: {e}")
            return {"consensus": "error", "confidence": 0.0, "ml_insights": {}}
    
    def _ml_sentiment_analysis(self, paper: Paper, research_question: str) -> float:
        """ML-based sentiment analysis for paper relevance"""
        # Simple rule-based sentiment with ML features
        abstract_lower = paper.abstract.lower()
        question_lower = research_question.lower()
        
        # Extract key terms
        question_terms = re.findall(r'\b\w+\b', question_lower)
        question_terms = [term for term in question_terms if len(term) > 3]
        
        # Positive and negative indicators
        positive_indicators = [
            'effective', 'improves', 'increases', 'beneficial', 'positive', 'significantly',
            'reduces', 'decreases', 'prevents', 'enhances', 'better', 'successful',
            'improvement', 'correlation', 'associated with', 'leads to'
        ]
        
        negative_indicators = [
            'ineffective', 'no effect', 'no difference', 'harmful', 'negative',
            'worse', 'fails', 'unsuccessful', 'no significant', 'not significant',
            'no improvement', 'no correlation', 'unrelated'
        ]
        
        # Calculate weighted sentiment score
        positive_score = sum(2 if indicator in abstract_lower else 0 for indicator in positive_indicators)
        negative_score = sum(2 if indicator in abstract_lower else 0 for indicator in negative_indicators)
        
        # Factor in relevance and citation count
        relevance_boost = paper.ml_relevance_score
        citation_boost = min(paper.citation_count / 100, 1.0)
        
        final_score = (positive_score - negative_score) * relevance_boost * (1 + citation_boost)
        
        # Normalize to [-1, 1] range
        return np.tanh(final_score / 10)
    
    def _generate_ml_explanation(self, papers: List[Paper], positive_pct: float, confidence: float) -> str:
        """Generate explanation using ML insights"""
        high_conf_count = len([p for p in papers if p.ml_summary_confidence > 0.7])
        avg_relevance = np.mean([p.ml_relevance_score for p in papers])
        
        base_explanation = f"ML analysis of {len(papers)} papers shows "
        
        if positive_pct >= 70:
            explanation = base_explanation + f"{positive_pct:.1f}% positive evidence with {confidence:.1f} confidence."
        elif positive_pct <= 30:
            explanation = base_explanation + f"{100-positive_pct:.1f}% negative evidence with {confidence:.1f} confidence."
        else:
            explanation = base_explanation + f"mixed results ({positive_pct:.1f}% positive) with {confidence:.1f} confidence."
        
        if high_conf_count > len(papers) * 0.6:
            explanation += f" {high_conf_count} papers show high ML confidence scores."
        
        if avg_relevance > 0.6:
            explanation += " Strong topical relevance detected by ML analysis."
        
        return explanation
    
    def summarize_with_ml(self, paper: Paper, research_question: str) -> Dict[str, str]:
        """Generate ML-enhanced paper summary"""
        if self.gemini_api_key:
            summary = self._ml_enhanced_gemini_summary(paper, research_question)
            if summary:
                return summary
        
        return self._ml_local_summary(paper, research_question)
    
    def _ml_enhanced_gemini_summary(self, paper: Paper, research_question: str) -> Optional[Dict[str, str]]:
        """ML-enhanced Gemini summarization"""
        try:
            import google.generativeai as genai
            
            genai.configure(api_key=self.gemini_api_key)
            model = genai.GenerativeModel('gemini-pro')
            
            # Enhanced prompt with ML insights
            prompt = f"""
            You are an AI research assistant with machine learning capabilities analyzing academic papers.
            
            Research Question: {research_question}
            
            Paper Analysis:
            - Title: {paper.title}
            - Authors: {', '.join(paper.authors[:5])}
            - Year: {paper.year}
            - Citations: {paper.citation_count}
            - ML Relevance Score: {paper.ml_relevance_score:.2f}
            - ML Confidence: {paper.ml_summary_confidence:.2f}
            - Abstract: {paper.abstract}
            
            Provide a structured analysis:
            
            KEY_FINDING: Main finding relevant to the research question (1 sentence)
            METHODOLOGY: Research methodology used (1 sentence)
            EVIDENCE_STRENGTH: Strong/Moderate/Limited based on citations and ML confidence
            RELEVANCE: High/Medium/Low based on ML relevance score
            ML_INSIGHTS: How ML analysis rates this paper's contribution
            IMPLICATIONS: Practical implications for the research question
            
            Format exactly as shown above with colons.
            """
            
            response = model.generate_content(prompt)
            result_text = response.text.strip()
            
            # Parse structured response
            sections = {}
            for line in result_text.split('\n'):
                if ':' in line:
                    key, value = line.split(':', 1)
                    sections[key.strip()] = value.strip()
            
            return {
                'key_finding': sections.get('KEY_FINDING', ''),
                'methodology': sections.get('METHODOLOGY', ''),
                'evidence_strength': sections.get('EVIDENCE_STRENGTH', ''),
                'relevance': sections.get('RELEVANCE', ''),
                'ml_insights': sections.get('ML_INSIGHTS', ''),
                'implications': sections.get('IMPLICATIONS', '')
            }
            
        except Exception as e:
            logger.error(f"Error with ML-enhanced Gemini: {e}")
            return None
    
    def _ml_local_summary(self, paper: Paper, research_question: str) -> Dict[str, str]:
        """ML-enhanced local summarization"""
        abstract = paper.abstract
        sentences = [s.strip() for s in abstract.split('.') if s.strip()]
        
        # ML-enhanced key finding extraction
        key_finding = sentences[0] if sentences else "Key finding not available."
        
        # ML-based evidence strength assessment
        if paper.ml_summary_confidence > 0.7 and paper.citation_count > 50:
            evidence_strength = "Strong"
        elif paper.ml_summary_confidence > 0.5 and paper.citation_count > 10:
            evidence_strength = "Moderate"
        else:
            evidence_strength = "Limited"
        
        # ML-based relevance assessment
        if paper.ml_relevance_score > 0.6:
            relevance = "High"
        elif paper.ml_relevance_score > 0.3:
            relevance = "Medium"
        else:
            relevance = "Low"
        
        # ML insights
        ml_insights = f"ML confidence: {paper.ml_summary_confidence:.2f}, Relevance: {paper.ml_relevance_score:.2f}"
        
        return {
            'key_finding': key_finding,
            'methodology': "Methodology details not extracted locally.",
            'evidence_strength': evidence_strength,
            'relevance': relevance,
            'ml_insights': ml_insights,
            'implications': f"This {paper.year} study contributes {evidence_strength.lower()} evidence with {relevance.lower()} relevance."
        }

class ChatbotService:
    """Chatbot service for conversational interaction with research papers"""
    
    def __init__(self, papers: List[Paper], summaries: List[Dict]):
        self.papers = papers
        self.summaries = summaries
        self.chat_history = []
        self.gemini_api_key = os.getenv('GEMINI_API_KEY')
    
    def set_gemini_api_key(self, api_key: str):
        self.gemini_api_key = api_key
    
    def chat_with_papers(self, user_question: str) -> str:
        """Process user questions about the research papers"""
        if not self.papers:
            return "No papers are currently loaded. Please search for papers first."
        
        # Add to chat history
        self.chat_history.append({"role": "user", "content": user_question})
        
        if self.gemini_api_key:
            response = self._chat_with_gemini(user_question)
        else:
            response = self._chat_locally(user_question)
        
        # Add response to history
        self.chat_history.append({"role": "assistant", "content": response})
        
        return response
    
    def _chat_with_gemini(self, question: str) -> str:
        """Chat using Gemini with paper context"""
        try:
            import google.generativeai as genai
            
            genai.configure(api_key=self.gemini_api_key)
            model = genai.GenerativeModel('gemini-pro')
            
            # Prepare context from papers
            context = "Available Research Papers:\n\n"
            for i, (paper, summary) in enumerate(zip(self.papers[:5], self.summaries[:5]), 1):
                context += f"{i}. {paper.title} ({paper.year})\n"
                context += f"   Authors: {', '.join(paper.authors[:3])}\n"
                context += f"   Key Finding: {summary.get('key_finding', 'Not available')}\n"
                context += f"   Citations: {paper.citation_count}\n\n"
            
            prompt = f"""
            You are an AI research assistant helping analyze academic papers. 
            Answer the user's question based on the provided research papers.
            
            {context}
            
            Chat History:
            {self._format_chat_history()}
            
            User Question: {question}
            
            Provide a helpful response based on the research papers. If the question
            is about a specific paper, reference it by number. Be concise but informative.
            """
            
            response = model.generate_content(prompt)
            return response.text.strip()
            
        except Exception as e:
            logger.error(f"Error in Gemini chat: {e}")
            return self._chat_locally(question)
    
    def _chat_locally(self, question: str) -> str:
        """Simple local chatbot responses"""
        question_lower = question.lower()
        
        if any(word in question_lower for word in ['summary', 'summarize']):
            return f"I found {len(self.papers)} papers on your research topic. Would you like me to elaborate on any specific paper's findings?"
        
        elif any(word in question_lower for word in ['method', 'methodology']):
            methods = []
            for i, summary in enumerate(self.summaries[:3], 1):
                if summary.get('methodology'):
                    methods.append(f"Paper {i}: {summary['methodology']}")
            
            if methods:
                return "Research methodologies used:\n" + "\n".join(methods)
            else:
                return "Methodology information is not available for the analyzed papers."
        
        elif any(word in question_lower for word in ['finding', 'result']):
            findings = []
            for i, summary in enumerate(self.summaries[:3], 1):
                if summary.get('key_finding'):
                    findings.append(f"Paper {i}: {summary['key_finding']}")
            
            if findings:
                return "Key findings from the papers:\n" + "\n".join(findings)
            else:
                return "Key findings information is not available."
        
        elif 'paper' in question_lower and any(char.isdigit() for char in question):
            # Extract paper number
            paper_num = re.search(r'\d+', question).group()
            try:
                idx = int(paper_num) - 1
                if 0 <= idx < len(self.papers):
                    paper = self.papers[idx]
                    return f"Paper {paper_num}: '{paper.title}' by {', '.join(paper.authors[:2])} ({paper.year}). This paper has {paper.citation_count} citations and focuses on: {paper.abstract[:200]}..."
                else:
                    return f"Paper {paper_num} is not available. I have {len(self.papers)} papers loaded."
            except:
                return "Could not identify the paper number you're referring to."
        
        else:
            return f"I can help you with questions about the {len(self.papers)} research papers I've analyzed. You can ask about summaries, methodologies, findings, or specific papers by number."
    
    def _format_chat_history(self) -> str:
        """Format chat history for context"""
        if not self.chat_history:
            return "No previous conversation."
        
        formatted = ""
        for msg in self.chat_history[-4:]:  # Last 4 messages for context
            role = "User" if msg["role"] == "user" else "Assistant"
            formatted += f"{role}: {msg['content']}\n"
        
        return formatted

class DataManager:
    """Manage research session data and history"""
    
    def __init__(self):
        self.session_data = {
            'searches': [],
            'papers': [],
            'chat_history': [],
            'ml_insights': {}
        }
        self.data_file = 'research_session.pkl'
    
    def save_session(self, search_results: Dict, chat_history: List):
        """Save current session data"""
        try:
            self.session_data['searches'].append({
                'timestamp': datetime.now().isoformat(),
                'question': search_results.get('question', ''),
                'num_papers': len(search_results.get('papers', [])),
                'consensus': search_results.get('consensus_meter', {}).get('consensus', ''),
                'ml_confidence': search_results.get('consensus_meter', {}).get('confidence', 0.0)
            })
            
            self.session_data['chat_history'] = chat_history
            self.session_data['ml_insights'] = search_results.get('ml_insights', {})
            
            # Save to file (optional - for persistence)
            # with open(self.data_file, 'wb') as f:
            #     pickle.dump(self.session_data, f)
            
        except Exception as e:
            logger.error(f"Error saving session: {e}")
    
    def get_session_stats(self) -> Dict:
        """Get session statistics"""
        searches = self.session_data['searches']
        if not searches:
            return {'total_searches': 0}
        
        return {
            'total_searches': len(searches),
            'avg_papers_per_search': np.mean([s['num_papers'] for s in searches]),
            'recent_searches': searches[-5:],
            'consensus_distribution': {
                search['consensus']: len([s for s in searches if s['consensus'] == search['consensus']])
                for search in searches
            }
        }

class MLResearchAssistant:
    """Main ML-based research assistant"""
    
    def __init__(self):
        self.api = SemanticScholarAPI()
        self.ml_processor = MLPaperProcessor()
        self.summarizer = MLSummarizationService()
        self.data_manager = DataManager()
        self.current_papers = []
        self.current_summaries = []
        self.chatbot = None
    
    def search_and_analyze_ml(self, research_question: str, num_papers: int = 10) -> Dict[str, Any]:
        """Main ML-based search and analysis with robust error handling"""
        
        # Input validation
        if not research_question or not research_question.strip():
            st.error("❌ Please provide a valid research question.")
            return {"papers": [], "consensus_meter": None, "ml_insights": {}}
        
        st.write("🔍 **Step 1:** Searching academic databases...")
        
        try:
            # Search papers with error handling
            papers = self.api.search_papers(research_question.strip(), limit=num_papers)
            
            # Debug information (remove in production)
            logger.info(f"API returned: {type(papers)}, Length: {len(papers) if papers else 0}")
            
            # Check for None result
            if papers is None:
                st.error("❌ API connection failed. Please check your internet connection and try again.")
                return {"papers": [], "consensus_meter": None, "ml_insights": {}}
            
            # Check for empty results
            if isinstance(papers, list) and len(papers) == 0:
                st.warning(f"⚠️ No papers found for '{research_question}'. Try different keywords or a broader search.")
                return {"papers": [], "consensus_meter": None, "ml_insights": {}}
            
            # Ensure we have valid papers
            if not isinstance(papers, list) or not papers:
                st.error("❌ Invalid response from search API. Please try again.")
                return {"papers": [], "consensus_meter": None, "ml_insights": {}}
            
            st.success(f"✅ Found {len(papers)} relevant papers!")
            
        except requests.exceptions.RequestException as e:
            st.error(f"❌ Network error: Unable to connect to academic databases. Please check your connection.")
            logger.error(f"Network error: {e}")
            return {"papers": [], "consensus_meter": None, "ml_insights": {}}
        
        except requests.exceptions.Timeout:
            st.error("❌ Request timed out. The academic database is taking too long to respond.")
            return {"papers": [], "consensus_meter": None, "ml_insights": {}}
        
        except Exception as e:
            st.error(f"❌ Search failed: {str(e)}")
            logger.error(f"Unexpected search error: {e}")
            return {"papers": [], "consensus_meter": None, "ml_insights": {}}
        
        # ML Processing
        st.write("🤖 **Step 2:** Applying machine learning analysis...")
        try:
            papers = self.ml_processor.process_papers(papers, research_question)
        except Exception as e:
            st.warning(f"⚠️ ML processing encountered issues: {str(e)}")
            logger.error(f"ML processing error: {e}")
            # Continue with basic processing
        
        # Generate ML-based consensus
        st.write("📊 **Step 3:** Generating consensus analysis...")
        try:
            consensus_meter = self.summarizer.generate_ml_consensus(papers, research_question)
        except Exception as e:
            st.warning(f"⚠️ Consensus analysis failed: {str(e)}")
            logger.error(f"Consensus error: {e}")
            consensus_meter = {"consensus": "error", "confidence": 0.0, "ml_insights": {}}
        
        # Generate paper summaries
        st.write("📝 **Step 4:** Creating intelligent summaries...")
        progress_bar = st.progress(0)
        
        paper_summaries = []
        for i, paper in enumerate(papers):
            try:
                summary = self.summarizer.summarize_with_ml(paper, research_question)
                paper_summaries.append({
                    'paper': paper,
                    'summary': summary
                })
                progress_bar.progress((i + 1) / len(papers))
                time.sleep(0.1)
            except Exception as e:
                logger.error(f"Error summarizing paper {i+1}: {e}")
                # Add paper with basic summary
                paper_summaries.append({
                    'paper': paper,
                    'summary': {
                        'key_finding': 'Summary generation failed',
                        'methodology': 'Not available',
                        'evidence_strength': 'Unknown',
                        'relevance': 'Unknown',
                        'ml_insights': f'Error: {str(e)}',
                        'implications': 'Analysis incomplete'
                    }
                })
                continue
        
        progress_bar.empty()
        
        # Ensure we have at least some results
        if not paper_summaries:
            st.error("❌ Failed to process any papers. Please try a different search.")
            return {"papers": [], "consensus_meter": None, "ml_insights": {}}
        
        # Store current data for chatbot
        self.current_papers = papers
        self.current_summaries = [ps['summary'] for ps in paper_summaries]
        
        # Initialize chatbot with current papers
        try:
            self.chatbot = ChatbotService(papers, self.current_summaries)
            if hasattr(self.summarizer, 'gemini_api_key') and self.summarizer.gemini_api_key:
                self.chatbot.set_gemini_api_key(self.summarizer.gemini_api_key)
        except Exception as e:
            logger.error(f"Chatbot initialization error: {e}")
            self.chatbot = None
        
        # ML Insights with error handling
        try:
            ml_insights = {
                'paper_clusters': self.ml_processor.get_paper_clusters(),
                'avg_relevance': np.mean([getattr(p, 'ml_relevance_score', 0.0) for p in papers]),
                'high_confidence_count': len([p for p in papers if getattr(p, 'ml_summary_confidence', 0.0) > 0.7]),
                'recent_papers_ratio': len([p for p in papers if p.year >= 2020]) / len(papers) if papers else 0.0,
            }
        except Exception as e:
            logger.error(f"ML insights error: {e}")
            ml_insights = {
                'paper_clusters': {},
                'avg_relevance': 0.0,
                'high_confidence_count': 0,
                'recent_papers_ratio': 0.0,
            }
        
        results = {
            'question': research_question,
            'papers': paper_summaries,
            'consensus_meter': consensus_meter,
            'ml_insights': ml_insights,
            'total_found': len(papers)
        }
        
        # Save session data
        try:
            self.data_manager.save_session(results, [])
        except Exception as e:
            logger.error(f"Session save error: {e}")
        
        st.success("🎯 **Analysis Complete!** ML-powered insights ready.")
        
        return results

    
    def chat_with_research(self, user_question: str) -> str:
        """Chat interface for research papers"""
        if not self.chatbot:
            return "Please search for papers first before asking questions."
        
        return self.chatbot.chat_with_papers(user_question)
    
    def get_similar_papers(self, paper_index: int) -> List[Tuple[Paper, float]]:
        """Get ML-based similar papers"""
        return self.ml_processor.find_similar_papers(paper_index, top_k=3)

def main():
    """Main Streamlit application"""
    
    st.set_page_config(
        page_title="ML Research Assistant - Final Year Project",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    # Enhanced CSS with ML theme
    st.markdown("""
    <style>
    .main-header {
        text-align: center;
        padding: 2rem 0;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        margin: -1rem -1rem 2rem -1rem;
        border-radius: 15px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }
    .ml-badge {
        background: linear-gradient(45deg, #ff6b6b, #ee5a24);
        color: white;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
        display: inline-block;
        margin: 0.2rem;
    }
    .consensus-meter {
        background: white;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.1);
        border-left: 5px solid #667eea;
    }
    .paper-card {
        border: 1px solid #e0e0e0;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1rem 0;
        background: white;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
        transition: all 0.3s ease;
        border-left: 4px solid #667eea;
    }
    .paper-card:hover {
        box-shadow: 0 6px 25px rgba(0,0,0,0.15);
        transform: translateY(-3px);
    }
    .paper-title {
        font-size: 1.3rem;
        font-weight: bold;
        color: #2c3e50;
        margin-bottom: 0.8rem;
        line-height: 1.4;
    }
    .paper-meta {
        color: #666;
        font-size: 0.9rem;
        margin-bottom: 1rem;
        padding: 0.5rem 0;
        border-bottom: 1px solid #f0f0f0;
    }
    .ml-score {
        background: #e8f4fd;
        border: 1px solid #1976d2;
        border-radius: 8px;
        padding: 0.5rem;
        margin: 0.5rem 0;
        font-size: 0.9rem;
    }
    .synthesis-box {
        background: linear-gradient(135deg, #f8f9ff 0%, #e8f4fd 100%);
        border: 2px solid #667eea;
        border-radius: 15px;
        padding: 1.5rem;
        margin: 1.5rem 0;
        color: #2c3e50;
    }
    .chat-container {
        background: #f8f9fa;
        border-radius: 15px;
        padding: 1rem;
        margin: 1rem 0;
        border: 1px solid #dee2e6;
    }
    .chat-message {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        border-left: 4px solid #28a745;
    }
    .user-message {
        background: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .evidence-badge {
        display: inline-block;
        padding: 0.3rem 0.8rem;
        border-radius: 20px;
        font-size: 0.8rem;
        font-weight: bold;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    .evidence-strong { background: #d4edda; color: #155724; }
    .evidence-moderate { background: #fff3cd; color: #856404; }
    .evidence-limited { background: #f8d7da; color: #721c24; }
    .relevance-high { background: #cce5ff; color: #004085; }
    .relevance-medium { background: #e2e3e5; color: #383d41; }
    .relevance-low { background: #f8f9fa; color: #6c757d; }
    .consensus-positive { 
        background: linear-gradient(90deg, #28a745, #20c997);
        color: white;
    }
    .consensus-negative {
        background: linear-gradient(90deg, #dc3545, #fd7e14);
        color: white;
    }
    .consensus-mixed {
        background: linear-gradient(90deg, #ffc107, #fd7e14);
        color: #212529;
    }
    .stats-card {
        background: white;
        border-radius: 10px;
        padding: 1rem;
        margin: 0.5rem 0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.1);
        text-align: center;
    }
    </style>""", unsafe_allow_html=True)
    
    # Main header
    st.markdown("""
    <div class="main-header">
        <h1>🤖 ML Research Assistant</h1>
        <p>Final Year Project - Machine Learning Based Academic Research Analysis</p>
        <span class="ml-badge">Powered by NLP & ML</span>
        <span class="ml-badge">TF-IDF Vectorization</span>
        <span class="ml-badge">K-Means Clustering</span>
    </div>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if 'ml_assistant' not in st.session_state:
        st.session_state.ml_assistant = MLResearchAssistant()
    
    if 'search_results' not in st.session_state:
        st.session_state.search_results = None
    
    if 'chat_history' not in st.session_state:
        st.session_state.chat_history = []
    
    # Sidebar for history and stats
    with st.sidebar:
        st.header("👤 Research Profile")
        
        # User info section
        with st.expander("📊 Session Statistics"):
            stats = st.session_state.ml_assistant.data_manager.get_session_stats()
            
            col1, col2 = st.columns(2)
            with col1:
                st.markdown(f"""
                <div class="stats-card">
                    <h3>{stats.get('total_searches', 0)}</h3>
                    <p>Searches</p>
                </div>
                """, unsafe_allow_html=True)
            
            with col2:
                avg_papers = stats.get('avg_papers_per_search', 0)
                st.markdown(f"""
                <div class="stats-card">
                    <h3>{avg_papers:.1f}</h3>
                    <p>Avg Papers</p>
                </div>
                """, unsafe_allow_html=True)
        
        # Search History
        st.subheader("📚 Search History")
        
        session_data = st.session_state.ml_assistant.data_manager.session_data
        if session_data['searches']:
            for i, search in enumerate(reversed(session_data['searches'][-5:]), 1):
                with st.expander(f"Search {len(session_data['searches']) - i + 1}"):
                    st.write(f"**Question:** {search['question'][:50]}...")
                    st.write(f"**Papers:** {search['num_papers']}")
                    st.write(f"**Consensus:** {search['consensus'].replace('_', ' ').title()}")
                    st.write(f"**ML Confidence:** {search['ml_confidence']:.2f}")
        else:
            st.info("No search history yet. Start by asking a research question!")
        
        # ML Settings
        st.subheader("⚙️ ML Configuration")
        
        gemini_key = st.text_input(
            "Gemini API Key",
            type="password",
            help="Optional: For enhanced AI summaries"
        )
        
        if gemini_key:
            st.session_state.ml_assistant.summarizer.set_gemini_api_key(gemini_key)
            st.success("✅ API Key Set!")
        
        num_papers = st.slider("Papers to Analyze", 5, 20, 10)
        
        # Clear history
        if st.button("🗑️ Clear History"):
            st.session_state.ml_assistant.data_manager.session_data = {
                'searches': [], 'papers': [], 'chat_history': [], 'ml_insights': {}
            }
            st.session_state.search_results = None
            st.session_state.chat_history = []
            st.success("History cleared!")
            st.rerun()
    
    # Main content area
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.header("🔍 Research Question")
        
        research_question = st.text_area(
            "What would you like to research?",
            placeholder="e.g., How does machine learning improve medical diagnosis accuracy?",
            help="Ask specific research questions. Our ML algorithms will find and analyze relevant academic papers.",
            height=100
        )
        
        search_button = st.button("🚀 Analyze with ML", type="primary", use_container_width=True)
    
    with col2:
        st.subheader("🤖 ML Features")
        st.markdown("""
        - **TF-IDF Vectorization** for relevance scoring
        - **Cosine Similarity** for paper matching
        - **K-Means Clustering** for grouping similar research
        - **Confidence Scoring** using multiple ML factors
        - **Sentiment Analysis** for consensus detection
        """)
    
    # Process search
    if search_button and research_question.strip():
        with st.spinner("🔬 Running ML analysis on academic papers..."):
            try:
                results = st.session_state.ml_assistant.search_and_analyze_ml(
                    research_question.strip(), 
                    num_papers=num_papers
                )
                
                st.session_state.search_results = results
                
                if results['papers']:
                    # Display ML Consensus Meter
                    consensus_meter = results['consensus_meter']
                    if consensus_meter:
                        st.markdown("## 🎯 ML-Powered Research Consensus")
                        
                        consensus_type = consensus_meter['consensus']
                        percentage = consensus_meter['percentage']
                        confidence = consensus_meter.get('confidence', 0.0)
                        
                        if 'positive' in consensus_type:
                            meter_class = "consensus-positive"
                            meter_text = f"✅ {percentage}% Evidence Supporting"
                        elif 'negative' in consensus_type:
                            meter_class = "consensus-negative"
                            meter_text = f"❌ {100-percentage}% Evidence Against"
                        else:
                            meter_class = "consensus-mixed"
                            meter_text = f"⚖️ Mixed Results ({percentage}% positive)"
                        
                        st.markdown(f"""
                        <div class="consensus-meter {meter_class}">
                            <h3>{meter_text}</h3>
                            <p><strong>ML Analysis:</strong> {consensus_meter['explanation']}</p>
                            <div style="margin-top: 1rem;">
                                <span class="ml-badge">ML Confidence: {confidence:.2f}</span>
                                <span class="ml-badge">Papers: {consensus_meter['total_papers']}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                    
                    # ML Insights Dashboard
                    ml_insights = results['ml_insights']
                    st.markdown("## 📊 ML Insights Dashboard")
                    
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric("Avg ML Relevance", f"{ml_insights['avg_relevance']:.2f}")
                    with col2:
                        st.metric("High Confidence Papers", ml_insights['high_confidence_count'])
                    with col3:
                        st.metric("Recent Papers %", f"{ml_insights['recent_papers_ratio']*100:.0f}%")
                    with col4:
                        st.metric("Total Clusters", len(ml_insights['paper_clusters']))
                    
                    # Research Synthesis
                    st.markdown("## 📝 Intelligent Research Synthesis")
                    synthesis_text = f"""
                    Based on ML analysis of {results['total_found']} academic papers, our algorithms identified 
                    key patterns and relationships. The research shows {consensus_meter['consensus'].replace('_', ' ')} 
                    consensus with {confidence:.2f} ML confidence score.
                    
                    **Key ML Findings:**
                    - Average relevance score: {ml_insights['avg_relevance']:.2f}/1.0
                    - {ml_insights['high_confidence_count']} papers exceed high confidence threshold
                    - {ml_insights['recent_papers_ratio']*100:.0f}% of research is from recent years (2020+)
                    - Papers clustered into {len(ml_insights['paper_clusters'])} distinct research themes
                    """
                    
                    st.markdown(f"""
                    <div class="synthesis-box">
                        <h4>🧠 ML-Generated Research Synthesis</h4>
                        <p>{synthesis_text}</p>
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Individual Papers with ML Scores
                    st.markdown("## 📚 ML-Analyzed Papers")
                    
                    for i, result in enumerate(results['papers'], 1):
                        paper = result['paper']
                        summary = result['summary']
                        
                        st.markdown(f"""
                        <div class="paper-card">
                            <div class="paper-title">
                                {i}. <a href="{paper.url}" target="_blank">{paper.title}</a>
                            </div>
                            <div class="paper-meta">
                                <strong>Authors:</strong> {', '.join(paper.authors[:3])}{'...' if len(paper.authors) > 3 else ''}<br>
                                <strong>Year:</strong> {paper.year} | 
                                <strong>Citations:</strong> {paper.citation_count} | 
                                <strong>Venue:</strong> {paper.venue or 'N/A'}
                            </div>
                            <div class="ml-score">
                                🤖 <strong>ML Relevance:</strong> {paper.ml_relevance_score:.3f} | 
                                <strong>ML Confidence:</strong> {paper.ml_summary_confidence:.3f} | 
                                <strong>Cluster:</strong> {paper.ml_cluster}
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        
                        if summary:
                            col1, col2 = st.columns([1, 1])
                            
                            with col1:
                                evidence_class = f"evidence-{summary.get('evidence_strength', 'limited').lower()}"
                                relevance_class = f"relevance-{summary.get('relevance', 'low').lower()}"
                                
                                st.markdown(f"""
                                <span class="evidence-badge {evidence_class}">
                                    {summary.get('evidence_strength', 'Limited')} Evidence
                                </span>
                                <span class="evidence-badge {relevance_class}">
                                    {summary.get('relevance', 'Low')} Relevance
                                </span>
                                """, unsafe_allow_html=True)
                                
                                st.write("**🔍 Key Finding:**")
                                st.write(summary.get('key_finding', 'Not available'))
                                
                                st.write("**⚗️ Methodology:**")
                                st.write(summary.get('methodology', 'Not specified'))
                            
                            with col2:
                                st.write("**🤖 ML Insights:**")
                                st.write(summary.get('ml_insights', 'Not available'))
                                
                                st.write("**💡 Implications:**")
                                st.write(summary.get('implications', 'Not available'))
                        
                        with st.expander(f"📄 Full Abstract - Paper {i}"):
                            st.write(paper.abstract)
                            if paper.pdf_url:
                                st.markdown(f"[📄 Access PDF]({paper.pdf_url})")
                
            except Exception as e:
                st.error(f"❌ Analysis error: {str(e)}")
    
    # Chatbot Interface
    if st.session_state.search_results and st.session_state.search_results['papers']:
        st.markdown("---")
        st.markdown("## 💬 Chat with Research Papers")
        st.markdown("Ask questions about the analyzed papers using natural language!")
        
        # Chat input
        chat_question = st.text_input(
            "Ask about the research:",
            placeholder="e.g., What methodology did paper 2 use? What are the main findings?",
            key="chat_input"
        )
        
        col1, col2 = st.columns([1, 4])
        with col1:
            send_button = st.button("💬 Ask", type="secondary")
        
        # Process chat
        if send_button and chat_question:
            with st.spinner("🤖 Processing your question..."):
                try:
                    response = st.session_state.ml_assistant.chat_with_research(chat_question)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        'question': chat_question,
                        'response': response,
                        'timestamp': datetime.now().strftime("%H:%M:%S")
                    })
                    
                except Exception as e:
                    st.error(f"Chat error: {str(e)}")
        
        # Display chat history
        if st.session_state.chat_history:
            st.markdown("### 💬 Conversation History")
            
            for i, chat in enumerate(reversed(st.session_state.chat_history[-5:]), 1):
                st.markdown(f"""
                <div class="chat-container">
                    <div class="chat-message user-message">
                        <strong>You ({chat['timestamp']}):</strong> {chat['question']}
                    </div>
                    <div class="chat-message">
                        <strong>🤖 Assistant:</strong> {chat['response']}
                    </div>
                </div>
                """, unsafe_allow_html=True)
    
    # Example questions for new users
    if not st.session_state.search_results:
        st.markdown("## 💡 Example ML Research Questions")
        
        example_questions = [
            "How effective is machine learning in medical image analysis?",
            "What are the applications of deep learning in natural language processing?",
            "How does artificial intelligence improve autonomous vehicle safety?",
            "What machine learning techniques are used in financial fraud detection?",
            "How effective are neural networks for climate change prediction?",
            "What are the ethical implications of AI in healthcare?"
        ]
        
        cols = st.columns(2)
        for i, question in enumerate(example_questions):
            col = cols[i % 2]
            if col.button(f"🔍 {question}", key=f"example_{i}"):
                st.experimental_set_query_params(question=question)
                st.rerun()
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style="text-align: center; color: #666; padding: 1rem;">
        🤖 <strong>ML Research Assistant</strong> - Final Year Project<br>
        <em>Machine Learning Based Academic Research Analysis System</em><br>
        Technologies: Python • Streamlit • Scikit-learn • TF-IDF • K-Means • NLP • Gemini AI
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()