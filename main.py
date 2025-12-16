import pandas as pd
from reportlab.lib.pagesizes import elevenSeventeen, letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate
from pca_analysis import add_pca_analysis_to_report
from clustering_analysis import add_clustering_analysis_to_report
from text_analysis import add_text_analysis_to_report
import nltk

# download nltk data
print("Downloading NLTK data...")
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt', quiet=True)
print("punkt downloaded")
try:
    nltk.data.find('corpora/stopwords')
except LookupError:
    nltk.download('stopwords', quiet=True)
print("stopwords downloaded")
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet', quiet=True)
print("wordnet downloaded")
try:
    nltk.data.find('taggers/averaged_perceptron_tagger')
except LookupError:
    nltk.download('averaged_perceptron_tagger', quiet=True)
print("averaged_perceptron_tagger downloaded")
print("NLTK data downloaded")

# Create PDF report
doc = SimpleDocTemplate("statistics_report.pdf", pagesize=elevenSeventeen)
styles = getSampleStyleSheet()
story = []

# Generate PDF report
add_pca_analysis_to_report(story)
add_clustering_analysis_to_report(story)
add_text_analysis_to_report(story)

# Build PDF
doc.build(story)
print(f"PDF report generated: statistics_report.pdf")
