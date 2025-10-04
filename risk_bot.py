"""
Risk Identification Bot 🏆 - Text Analytics Risk Manager
A comprehensive system for detecting, categorizing, and evaluating project risks from documents.
"""

import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from textblob import TextBlob
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import PyPDF2
from docx import Document
import io
import base64
from collections import Counter
import seaborn as sns
from wordcloud import WordCloud
import warnings
warnings.filterwarnings('ignore')

class RiskIdentificationBot:
    """
    A comprehensive Risk Identification Bot that analyzes documents for potential project risks.
    """
    
    def __init__(self):
        self.setup_risk_keywords()
        self.setup_sentiment_analyzer()
        
    def setup_risk_keywords(self):
        """Initialize risk detection keywords and categories."""
        self.risk_keywords = {
            'Schedule Risk': [
                'delay', 'postponed', 'extended', 'deadline', 'timeline', 'schedule',
                'late', 'behind', 'overtime', 'rush', 'urgent', 'critical path',
                'milestone', 'delivery', 'completion', 'due date', 'time constraint'
            ],
            'Cost Risk': [
                'budget', 'cost', 'expense', 'overrun', 'insufficient', 'funding',
                'financial', 'money', 'expensive', 'cheap', 'afford', 'allocate',
                'spend', 'investment', 'return', 'profit', 'loss', 'break-even'
            ],
            'Resource Risk': [
                'shortage', 'unavailable', 'staff', 'personnel', 'team', 'skill',
                'expertise', 'capacity', 'workload', 'overload', 'understaffed',
                'hiring', 'training', 'knowledge', 'experience', 'competency'
            ],
            'Technical Risk': [
                'failure', 'bug', 'error', 'system', 'integration', 'compatibility',
                'performance', 'security', 'vulnerability', 'outage', 'downtime',
                'maintenance', 'upgrade', 'migration', 'deployment', 'testing'
            ],
            'External Risk': [
                'supplier', 'vendor', 'contractor', 'third-party', 'external',
                'regulatory', 'compliance', 'legal', 'environmental', 'market',
                'competition', 'economy', 'political', 'weather', 'disaster'
            ]
        }
        
        # Severity indicators
        self.severity_indicators = {
            'High': ['critical', 'severe', 'urgent', 'immediate', 'emergency', 'crisis', 'disaster'],
            'Medium': ['important', 'significant', 'concerning', 'problematic', 'challenging'],
            'Low': ['possible', 'potential', 'minor', 'slight', 'manageable']
        }
        
    def setup_sentiment_analyzer(self):
        """Initialize sentiment analysis tools."""
        self.sentiment_analyzer = SentimentIntensityAnalyzer()
        
    def extract_text_from_document(self, uploaded_file):
        """Extract text from uploaded document (PDF, DOCX, or TXT)."""
        try:
            if uploaded_file.type == "application/pdf":
                pdf_reader = PyPDF2.PdfReader(uploaded_file)
                text = ""
                for page in pdf_reader.pages:
                    text += page.extract_text()
                return text
                
            elif uploaded_file.type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
                doc = Document(uploaded_file)
                text = ""
                for paragraph in doc.paragraphs:
                    text += paragraph.text + "\n"
                return text
                
            elif uploaded_file.type == "text/plain":
                return str(uploaded_file.read(), "utf-8")
            else:
                return None
        except Exception as e:
            st.error(f"Error extracting text: {str(e)}")
            return None
    
    def detect_risks(self, text):
        """Detect risks in text using keyword matching and context analysis."""
        risks = []
        sentences = re.split(r'[.!?]+', text)
        
        for i, sentence in enumerate(sentences):
            sentence = sentence.strip()
            if not sentence:
                continue
                
            # Check for risk keywords in each category
            for category, keywords in self.risk_keywords.items():
                for keyword in keywords:
                    if keyword.lower() in sentence.lower():
                        # Get context (previous and next sentences)
                        context_start = max(0, i-1)
                        context_end = min(len(sentences), i+2)
                        context = ' '.join(sentences[context_start:context_end])
                        
                        # Calculate severity
                        severity = self.calculate_severity(sentence, context)
                        
                        # Calculate sentiment
                        sentiment = self.analyze_sentiment(sentence)
                        
                        risk = {
                            'category': category,
                            'sentence': sentence,
                            'context': context,
                            'keyword': keyword,
                            'severity': severity,
                            'sentiment': sentiment,
                            'confidence': self.calculate_confidence(sentence, keyword, severity)
                        }
                        risks.append(risk)
        
        # Remove duplicates and sort by severity
        unique_risks = self.remove_duplicate_risks(risks)
        return sorted(unique_risks, key=lambda x: self.severity_to_score(x['severity']), reverse=True)
    
    def calculate_severity(self, sentence, context):
        """Calculate risk severity based on keywords and context."""
        sentence_lower = sentence.lower()
        context_lower = context.lower()
        
        # Check for high severity indicators
        for indicator in self.severity_indicators['High']:
            if indicator in sentence_lower or indicator in context_lower:
                return 'High'
        
        # Check for medium severity indicators
        for indicator in self.severity_indicators['Medium']:
            if indicator in sentence_lower or indicator in context_lower:
                return 'Medium'
        
        # Check for low severity indicators
        for indicator in self.severity_indicators['Low']:
            if indicator in sentence_lower or indicator in context_lower:
                return 'Low'
        
        # Default to medium if no specific indicators found
        return 'Medium'
    
    def analyze_sentiment(self, text):
        """Analyze sentiment of the text."""
        blob = TextBlob(text)
        vader_scores = self.sentiment_analyzer.polarity_scores(text)
        
        return {
            'polarity': blob.sentiment.polarity,
            'subjectivity': blob.sentiment.subjectivity,
            'vader_compound': vader_scores['compound'],
            'vader_negative': vader_scores['neg'],
            'vader_neutral': vader_scores['neu'],
            'vader_positive': vader_scores['pos']
        }
    
    def calculate_confidence(self, sentence, keyword, severity):
        """Calculate confidence score for risk detection."""
        confidence = 0.5  # Base confidence
        
        # Increase confidence based on severity
        severity_scores = {'High': 0.3, 'Medium': 0.2, 'Low': 0.1}
        confidence += severity_scores.get(severity, 0.1)
        
        # Increase confidence based on keyword frequency in sentence
        keyword_count = sentence.lower().count(keyword.lower())
        confidence += min(keyword_count * 0.1, 0.2)
        
        # Increase confidence based on negative sentiment
        sentiment = self.analyze_sentiment(sentence)
        if sentiment['polarity'] < -0.1:
            confidence += 0.2
        
        return min(confidence, 1.0)
    
    def remove_duplicate_risks(self, risks):
        """Remove duplicate risks based on sentence similarity."""
        unique_risks = []
        seen_sentences = set()
        
        for risk in risks:
            sentence_key = risk['sentence'].lower().strip()
            if sentence_key not in seen_sentences:
                seen_sentences.add(sentence_key)
                unique_risks.append(risk)
        
        return unique_risks
    
    def severity_to_score(self, severity):
        """Convert severity to numerical score for sorting."""
        scores = {'High': 3, 'Medium': 2, 'Low': 1}
        return scores.get(severity, 0)
    
    def generate_recommendations(self, risk):
        """Generate mitigation recommendations based on risk category."""
        recommendations = {
            'Schedule Risk': [
                "Reallocate resources to critical tasks",
                "Extend timeline or adjust milestones",
                "Implement parallel work streams",
                "Add buffer time to critical path",
                "Prioritize tasks based on dependencies"
            ],
            'Cost Risk': [
                "Review and adjust budget allocation",
                "Negotiate additional funding or resources",
                "Reduce scope or defer non-critical features",
                "Implement cost monitoring and controls",
                "Explore alternative funding sources"
            ],
            'Resource Risk': [
                "Hire temporary staff or contractors",
                "Cross-train existing team members",
                "Reassign tasks based on availability",
                "Implement knowledge sharing sessions",
                "Consider outsourcing non-core activities"
            ],
            'Technical Risk': [
                "Conduct thorough code reviews and testing",
                "Implement automated testing and monitoring",
                "Create backup and recovery procedures",
                "Schedule regular system maintenance",
                "Establish technical support protocols"
            ],
            'External Risk': [
                "Establish backup suppliers or vendors",
                "Review and update contracts and agreements",
                "Monitor regulatory changes and compliance",
                "Develop contingency plans for external dependencies",
                "Build relationships with alternative partners"
            ]
        }
        
        category_recs = recommendations.get(risk['category'], ["Develop specific mitigation strategy"])
        return category_recs[0]  # Return first recommendation
    
    def generate_report(self, risks):
        """Generate comprehensive risk report."""
        if not risks:
            return "No risks detected in the document."
        
        report = f"# Risk Identification Report 🏆\n\n"
        report += f"**Total Risks Detected:** {len(risks)}\n\n"
        
        # Risk summary by category
        category_counts = Counter([risk['category'] for risk in risks])
        severity_counts = Counter([risk['severity'] for risk in risks])
        
        report += "## Risk Summary\n\n"
        report += "**By Category:**\n"
        for category, count in category_counts.most_common():
            report += f"- {category}: {count} risks\n"
        
        report += "\n**By Severity:**\n"
        for severity, count in severity_counts.most_common():
            report += f"- {severity}: {count} risks\n"
        
        report += "\n## Detailed Risk Analysis\n\n"
        
        for i, risk in enumerate(risks, 1):
            report += f"### Risk {i}: {risk['category']} ({risk['severity']} Severity)\n\n"
            report += f"**Detected Text:** {risk['sentence']}\n\n"
            report += f"**Context:** {risk['context']}\n\n"
            report += f"**Confidence Score:** {risk['confidence']:.2f}\n\n"
            report += f"**Sentiment Analysis:**\n"
            report += f"- Polarity: {risk['sentiment']['polarity']:.2f}\n"
            report += f"- Subjectivity: {risk['sentiment']['subjectivity']:.2f}\n"
            report += f"- VADER Compound: {risk['sentiment']['vader_compound']:.2f}\n\n"
            report += f"**Recommended Mitigation:** {self.generate_recommendations(risk)}\n\n"
            report += "---\n\n"
        
        return report
    
    def create_visualizations(self, risks):
        """Create visualizations for risk analysis."""
        if not risks:
            return None, None, None
        
        # Prepare data
        df = pd.DataFrame(risks)
        
        # 1. Risk Distribution by Category (Pie Chart)
        category_counts = df['category'].value_counts()
        fig_pie = px.pie(
            values=category_counts.values,
            names=category_counts.index,
            title="Risk Distribution by Category",
            color_discrete_sequence=px.colors.qualitative.Set3
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        
        # 2. Risk Severity Distribution (Bar Chart)
        severity_counts = df['severity'].value_counts()
        fig_bar = px.bar(
            x=severity_counts.index,
            y=severity_counts.values,
            title="Risk Distribution by Severity",
            color=severity_counts.values,
            color_continuous_scale="RdYlBu_r"
        )
        fig_bar.update_layout(
            xaxis_title="Severity Level",
            yaxis_title="Number of Risks",
            showlegend=False
        )
        
        # 3. Risk Confidence vs Sentiment Scatter Plot
        # Convert severity to numeric for size mapping
        severity_map = {'Low': 1, 'Medium': 2, 'High': 3}
        df['severity_numeric'] = df['severity'].map(severity_map)
        
        # Extract sentiment polarity from the sentiment dictionary
        df['sentiment_polarity'] = df['sentiment'].apply(lambda x: x['polarity'] if isinstance(x, dict) else 0)
        
        fig_scatter = px.scatter(
            df,
            x='sentiment_polarity',
            y='confidence',
            color='category',
            size='severity_numeric',
            title="Risk Confidence vs Sentiment Analysis",
            hover_data=['sentence', 'severity']
        )
        fig_scatter.update_layout(
            xaxis_title="Sentiment Score",
            yaxis_title="Confidence Score"
        )
        
        return fig_pie, fig_bar, fig_scatter
    
    def create_wordcloud(self, risks):
        """Create word cloud from risk text."""
        if not risks:
            return None
        
        # Combine all risk sentences
        text = ' '.join([risk['sentence'] for risk in risks])
        
        # Create word cloud
        wordcloud = WordCloud(
            width=800,
            height=400,
            background_color='white',
            colormap='Reds',
            max_words=100
        ).generate(text)
        
        return wordcloud

def main():
    """Main Streamlit application."""
    st.set_page_config(
        page_title="Risk Identification Bot 🏆",
        page_icon="🏆",
        layout="wide"
    )
    
    st.title("🏆 Risk Identification Bot")
    st.markdown("**Made by Jalaj P Patel**")
    st.markdown("**Text Analytics Risk Manager** - Automatically detect and analyze project risks from documents")
    
    # Initialize bot
    if 'bot' not in st.session_state:
        st.session_state.bot = RiskIdentificationBot()
    
    # Sidebar for input options
    st.sidebar.header("📁 Input Options")
    input_method = st.sidebar.radio(
        "Choose input method:",
        ["Upload Document", "Paste Text"]
    )
    
    text = ""
    
    if input_method == "Upload Document":
        uploaded_file = st.sidebar.file_uploader(
            "Upload a document",
            type=['pdf', 'docx', 'txt'],
            help="Supported formats: PDF, DOCX, TXT"
        )
        
        if uploaded_file:
            with st.spinner("Extracting text from document..."):
                text = st.session_state.bot.extract_text_from_document(uploaded_file)
                if text:
                    st.sidebar.success("✅ Document processed successfully!")
                else:
                    st.sidebar.error("❌ Failed to extract text from document")
    
    else:  # Paste Text
        text = st.sidebar.text_area(
            "Paste your text here:",
            height=200,
            help="Paste project documents, requirements, or any text to analyze for risks"
        )
    
    # Main analysis section
    if text:
        st.header("🔍 Risk Analysis")
        
        # Analyze button
        if st.button("🚀 Analyze Risks", type="primary"):
            with st.spinner("Analyzing text for risks..."):
                risks = st.session_state.bot.detect_risks(text)
                
                if risks:
                    st.success(f"✅ Found {len(risks)} potential risks!")
                    
                    # Display risk summary
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.metric("Total Risks", len(risks))
                    
                    with col2:
                        high_risks = len([r for r in risks if r['severity'] == 'High'])
                        st.metric("High Severity", high_risks)
                    
                    with col3:
                        categories = len(set([r['category'] for r in risks]))
                        st.metric("Risk Categories", categories)
                    
                    # Create tabs for different views
                    tab1, tab2, tab3, tab4 = st.tabs(["📊 Visualizations", "📋 Risk Details", "📄 Full Report", "☁️ Word Cloud"])
                    
                    with tab1:
                        st.subheader("Risk Analysis Visualizations")
                        
                        # Create visualizations
                        fig_pie, fig_bar, fig_scatter = st.session_state.bot.create_visualizations(risks)
                        
                        if fig_pie and fig_bar and fig_scatter:
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.plotly_chart(fig_pie, use_container_width=True)
                            
                            with col2:
                                st.plotly_chart(fig_bar, use_container_width=True)
                            
                            st.plotly_chart(fig_scatter, use_container_width=True)
                    
                    with tab2:
                        st.subheader("Detailed Risk Analysis")
                        
                        # Create DataFrame for display
                        df = pd.DataFrame(risks)
                        df_display = df[['category', 'severity', 'sentence', 'confidence']].copy()
                        df_display['confidence'] = df_display['confidence'].round(2)
                        df_display.columns = ['Category', 'Severity', 'Risk Text', 'Confidence']
                        
                        st.dataframe(df_display, use_container_width=True)
                        
                        # Individual risk details
                        for i, risk in enumerate(risks, 1):
                            with st.expander(f"Risk {i}: {risk['category']} ({risk['severity']} Severity)"):
                                st.write(f"**Detected Text:** {risk['sentence']}")
                                st.write(f"**Context:** {risk['context']}")
                                st.write(f"**Confidence:** {risk['confidence']:.2f}")
                                st.write(f"**Sentiment Polarity:** {risk['sentiment']['polarity']:.2f}")
                                st.write(f"**Recommended Mitigation:** {st.session_state.bot.generate_recommendations(risk)}")
                    
                    with tab3:
                        st.subheader("Full Risk Report")
                        report = st.session_state.bot.generate_report(risks)
                        st.markdown(report)
                        
                        # Download button for report
                        st.download_button(
                            label="📥 Download Report",
                            data=report,
                            file_name="risk_analysis_report.md",
                            mime="text/markdown"
                        )
                    
                    with tab4:
                        st.subheader("Risk Word Cloud")
                        wordcloud = st.session_state.bot.create_wordcloud(risks)
                        if wordcloud:
                            fig, ax = plt.subplots(figsize=(10, 5))
                            ax.imshow(wordcloud, interpolation='bilinear')
                            ax.axis('off')
                            st.pyplot(fig)
                
                else:
                    st.info("ℹ️ No risks detected in the provided text. This could mean the document doesn't contain risk indicators, or the text is too short for analysis.")
    
    else:
        st.info("👆 Please upload a document or paste text in the sidebar to begin risk analysis.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "**Risk Identification Bot 🏆** | Made by **Jalaj P Patel** | Built with Streamlit | "
        "Text Analytics & Risk Management System"
    )

if __name__ == "__main__":
    main()
