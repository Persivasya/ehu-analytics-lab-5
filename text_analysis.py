import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import re
import string
import os
from wordcloud import WordCloud
import nltk
from nltk.tokenize import word_tokenize, sent_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, LancasterStemmer, SnowballStemmer
from nltk.stem import WordNetLemmatizer
from pdf_functions import add_title, add_heading, add_text, add_statistics_table, add_image_to_story

def generate_text_example():
    """
    Generate a sample text for analysis.
    
    Returns:
    --------
    str : Sample text
    """
    text = """
    Machine learning is a fascinating field that has revolutionized how we approach data analysis. 
    Natural language processing, or NLP, is a subset of machine learning that focuses on understanding 
    and processing human language. Text preprocessing is crucial in NLP tasks, as raw text data often 
    contains noise, inconsistencies, and irrelevant information.
    
    Tokenization is the process of breaking down text into individual words or tokens. This is the 
    first step in most text analysis pipelines. After tokenization, we typically remove stop words, 
    which are common words that don't carry much meaning, such as 'the', 'a', 'an', 'and', 'or', etc.
    
    Stemming and lemmatization are techniques used to reduce words to their root forms. Stemming 
    is a simpler approach that chops off word endings, while lemmatization uses vocabulary and 
    morphological analysis to return the base or dictionary form of a word. For example, 'running' 
    would become 'run' through lemmatization, but might become 'runn' through aggressive stemming.
    
    Different stemmers have different approaches. The Porter stemmer is one of the most popular and 
    gentle stemmers. The Lancaster stemmer is more aggressive and can sometimes over-stem words. 
    The Snowball stemmer, also known as the Porter2 stemmer, is an improvement over the original 
    Porter stemmer and supports multiple languages.
    
    Word clouds are excellent visualization tools for text data. They display the most frequent 
    words in a text, with word size proportional to frequency. This provides a quick visual summary 
    of the main themes and topics in a document or corpus.
    
    Exploratory data analysis on text data helps us understand the characteristics of our dataset. 
    We can analyze word frequencies, identify common terms, and discover patterns that might not 
    be immediately obvious from reading the raw text.
    """
    return text.strip()


def text_cleansing(text):
    """
    Clean the text by removing special characters, extra whitespace, etc.
    
    Parameters:
    -----------
    text : str
        Raw text to clean
    
    Returns:
    --------
    str : Cleaned text
    """
    # Convert to lowercase
    text = text.lower()
    
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
    
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    
    # Remove special characters but keep spaces and basic punctuation
    text = re.sub(r'[^\w\s]', ' ', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text)
    
    # Remove leading/trailing whitespace
    text = text.strip()
    
    return text


def tokenize_text(text):
    """
    Tokenize text into words.
    
    Parameters:
    -----------
    text : str
        Text to tokenize
    
    Returns:
    --------
    list : List of tokens
    """
    tokens = word_tokenize(text)
    return tokens


def remove_stopwords(tokens, language='english'):
    """
    Remove stop words from tokens.
    
    Parameters:
    -----------
    tokens : list
        List of tokens
    language : str
        Language for stopwords (default: 'english')
    
    Returns:
    --------
    list : Tokens without stop words
    """
    stop_words = set(stopwords.words(language))
    filtered_tokens = [token for token in tokens if token not in stop_words and token.isalnum()]
    return filtered_tokens


def apply_stemming(tokens, stemmer_type='porter'):
    """
    Apply stemming to tokens.
    
    Parameters:
    -----------
    tokens : list
        List of tokens
    stemmer_type : str
        Type of stemmer: 'porter', 'lancaster', or 'snowball'
    
    Returns:
    --------
    list : Stemmed tokens
    """
    if stemmer_type == 'porter':
        stemmer = PorterStemmer()
    elif stemmer_type == 'lancaster':
        stemmer = LancasterStemmer()
    elif stemmer_type == 'snowball':
        stemmer = SnowballStemmer('english')
    else:
        raise ValueError(f"Unknown stemmer type: {stemmer_type}")
    
    stemmed_tokens = [stemmer.stem(token) for token in tokens]
    return stemmed_tokens


def apply_lemmatization(tokens):
    """
    Apply lemmatization to tokens.
    
    Parameters:
    -----------
    tokens : list
        List of tokens
    
    Returns:
    --------
    list : Lemmatized tokens
    """
    lemmatizer = WordNetLemmatizer()
    lemmatized_tokens = [lemmatizer.lemmatize(token) for token in tokens]
    return lemmatized_tokens


def compare_stemming_lemmatization(tokens):
    """
    Compare different stemmers and lemmatization.
    
    Parameters:
    -----------
    tokens : list
        List of tokens
    
    Returns:
    --------
    dict : Comparison results
    """
    # Get unique tokens for comparison
    unique_tokens = list(set(tokens))
    sample_tokens = unique_tokens[:20]  # Compare first 20 unique tokens
    
    comparison_data = []
    for token in sample_tokens:
        porter_stem = PorterStemmer().stem(token)
        lancaster_stem = LancasterStemmer().stem(token)
        snowball_stem = SnowballStemmer('english').stem(token)
        lemma = WordNetLemmatizer().lemmatize(token)
        
        comparison_data.append({
            'Original': token,
            'Porter': porter_stem,
            'Lancaster': lancaster_stem,
            'Snowball': snowball_stem,
            'Lemmatization': lemma
        })
    
    comparison_df = pd.DataFrame(comparison_data)
    return comparison_df


def create_word_frequency_histogram(tokens, top_n=20, save_path=None):
    """
    Create a histogram of word frequencies.
    
    Parameters:
    -----------
    tokens : list
        List of tokens
    top_n : int
        Number of top words to display (default: 20)
    save_path : str, optional
        Path to save the histogram. If None, saves to images/ directory.
    """
    # Create images directory if it doesn't exist
    images_dir = 'images'
    os.makedirs(images_dir, exist_ok=True)
    
    if save_path is None:
        save_path = os.path.join(images_dir, 'word_frequency_histogram.png')
    
    word_freq = Counter(tokens)
    most_common = word_freq.most_common(top_n)
    
    words, frequencies = zip(*most_common)
    
    plt.figure(figsize=(12, 6))
    plt.barh(range(len(words)), frequencies, color='steelblue')
    plt.yticks(range(len(words)), words)
    plt.xlabel('Frequency')
    plt.ylabel('Words')
    plt.title(f'Top {top_n} Most Frequent Words')
    plt.gca().invert_yaxis()
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    
    return word_freq, most_common


def create_wordcloud(tokens, save_path=None):
    """
    Create a word cloud from tokens.
    
    Parameters:
    -----------
    tokens : list
        List of tokens
    save_path : str, optional
        Path to save the word cloud. If None, saves to images/ directory.
    """
    # Create images directory if it doesn't exist
    images_dir = 'images'
    os.makedirs(images_dir, exist_ok=True)
    
    if save_path is None:
        save_path = os.path.join(images_dir, 'wordcloud.png')
    
    # Join tokens into text
    text = ' '.join(tokens)
    
    # Create word cloud
    wordcloud = WordCloud(width=800, height=400, 
                         background_color='white',
                         max_words=100,
                         colormap='viridis').generate(text)
    
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title('Word Cloud Visualization', fontsize=16, pad=20)
    plt.tight_layout()
    
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()


def perform_text_analysis(text=None):
    """
    Perform complete text analysis pipeline.
    
    Parameters:
    -----------
    text : str, optional
        Text to analyze. If None, generates sample text.
    
    Returns:
    --------
    dict : Dictionary containing analysis results
    """
    if text is None:
        text = generate_text_example()
    
    print("Starting text analysis...")
    print(f"Original text length: {len(text)} characters")
    
    # Step 1: Cleansing
    cleaned_text = text_cleansing(text)
    print(f"After cleansing: {len(cleaned_text)} characters")
    
    # Step 2: Tokenization
    tokens = tokenize_text(cleaned_text)
    print(f"Number of tokens: {len(tokens)}")
    
    # Step 3: Remove stop words
    tokens_no_stopwords = remove_stopwords(tokens)
    print(f"Tokens after removing stop words: {len(tokens_no_stopwords)}")
    
    # Step 4: Stemming comparison
    porter_stemmed = apply_stemming(tokens_no_stopwords, 'porter')
    lancaster_stemmed = apply_stemming(tokens_no_stopwords, 'lancaster')
    snowball_stemmed = apply_stemming(tokens_no_stopwords, 'snowball')
    
    # Step 5: Lemmatization
    lemmatized = apply_lemmatization(tokens_no_stopwords)
    
    # Compare stemmers and lemmatization
    comparison_df = compare_stemming_lemmatization(tokens_no_stopwords)
    
    # Create visualizations
    # Word frequency histogram (using lemmatized tokens)
    word_freq, most_common = create_word_frequency_histogram(lemmatized, top_n=20)
    
    # Word cloud (using lemmatized tokens)
    create_wordcloud(lemmatized)
    
    # Create comparison visualization for stemmers
    sample_words = ['running', 'flies', 'better', 'studies', 'happily', 'beautifully', 
                    'analyzing', 'processed', 'learning', 'stemming']
    
    comparison_viz_data = []
    for word in sample_words:
        comparison_viz_data.append({
            'Original': word,
            'Porter': PorterStemmer().stem(word),
            'Lancaster': LancasterStemmer().stem(word),
            'Snowball': SnowballStemmer('english').stem(word),
            'Lemmatization': WordNetLemmatizer().lemmatize(word)
        })
    
    comparison_viz_df = pd.DataFrame(comparison_viz_data)
    
    # Create statistics
    stats = {
        'original_length': len(text),
        'cleaned_length': len(cleaned_text),
        'total_tokens': len(tokens),
        'tokens_after_stopwords': len(tokens_no_stopwords),
        'unique_tokens': len(set(tokens_no_stopwords)),
        'unique_porter_stemmed': len(set(porter_stemmed)),
        'unique_lancaster_stemmed': len(set(lancaster_stemmed)),
        'unique_snowball_stemmed': len(set(snowball_stemmed)),
        'unique_lemmatized': len(set(lemmatized))
    }
    
    return {
        'original_text': text,
        'cleaned_text': cleaned_text,
        'tokens': tokens,
        'tokens_no_stopwords': tokens_no_stopwords,
        'porter_stemmed': porter_stemmed,
        'lancaster_stemmed': lancaster_stemmed,
        'snowball_stemmed': snowball_stemmed,
        'lemmatized': lemmatized,
        'comparison_df': comparison_df,
        'comparison_viz_df': comparison_viz_df,
        'word_freq': word_freq,
        'most_common': most_common,
        'stats': stats,
        'wordcloud_path': os.path.join('images', 'wordcloud.png'),
        'histogram_path': os.path.join('images', 'word_frequency_histogram.png')
    }


def add_text_analysis_to_report(story, text=None):
    """
    Perform text analysis and add results to PDF report.
    
    Parameters:
    -----------
    story : list
        The PDF story list from main.py
    text : str, optional
        Text to analyze. If None, generates sample text.
    """
    # Perform analysis
    results = perform_text_analysis(text)
    
    # Add title
    add_title(story, "Text Analysis: Preprocessing and EDA")
    
    # Add section about text preprocessing
    add_heading(story, "Text Preprocessing Pipeline")
    
    add_heading(story, "1. Text Cleansing")
    add_text(story, "Text cleansing involves removing URLs, email addresses, special characters, "
                    "and normalizing whitespace. The text is also converted to lowercase.")
    add_text(story, f"Original text length: {results['stats']['original_length']} characters")
    add_text(story, f"After cleansing: {results['stats']['cleaned_length']} characters")
    
    add_heading(story, "2. Tokenization")
    add_text(story, "Tokenization is the process of breaking down text into individual words or tokens.")
    add_text(story, f"Total tokens: {results['stats']['total_tokens']}")
    
    add_heading(story, "3. Stop Words Removal")
    add_text(story, "Stop words are common words that don't carry much meaning (e.g., 'the', 'a', 'an', 'and'). "
                    "Removing them helps focus on meaningful content.")
    add_text(story, f"Tokens after removing stop words: {results['stats']['tokens_after_stopwords']}")
    add_text(story, f"Unique tokens: {results['stats']['unique_tokens']}")
    
    add_heading(story, "4. Stemming and Lemmatization")
    add_text(story, "Stemming and lemmatization reduce words to their root forms. "
                    "Stemming is simpler and chops off word endings, while lemmatization uses "
                    "vocabulary and morphological analysis to return the base form.")
    
    add_heading(story, "Comparison of Stemmers and Lemmatization")
    add_text(story, "The following table compares different stemmers (Porter, Lancaster, Snowball) "
                    "and lemmatization on sample words:")
    
    # Create comparison table
    comparison_table = results['comparison_viz_df'].copy()
    comparison_table.set_index('Original', inplace=True)
    add_statistics_table(story, comparison_table)
    
    add_heading(story, "Differences Between Stemming and Lemmatization")
    differences_text = (
        "Stemming and lemmatization both aim to reduce words to their root forms, but they differ in approach:\n\n"
        "• Stemming: Uses heuristics to chop off word endings. It's faster but can produce non-words "
        "(e.g., 'running' → 'runn'). Different stemmers have different levels of aggressiveness:\n"
        "  - Porter: Gentle, widely used, produces reasonable results\n"
        "  - Lancaster: More aggressive, can over-stem words\n"
        "  - Snowball: Improved Porter stemmer, supports multiple languages\n\n"
        "• Lemmatization: Uses vocabulary and morphological analysis to return the base or dictionary form. "
        "It's more accurate but slower (e.g., 'running' → 'run', 'better' → 'good').\n\n"
        "In general, lemmatization produces better results for downstream NLP tasks, but stemming "
        "is faster and may be sufficient for some applications."
    )
    add_text(story, differences_text)
    
    # Add statistics
    add_heading(story, "Vocabulary Reduction Statistics")
    stats_text = (
        f"Unique tokens after processing:\n"
        f"• Original (no stopwords): {results['stats']['unique_tokens']}\n"
        f"• Porter stemmed: {results['stats']['unique_porter_stemmed']}\n"
        f"• Lancaster stemmed: {results['stats']['unique_lancaster_stemmed']}\n"
        f"• Snowball stemmed: {results['stats']['unique_snowball_stemmed']}\n"
        f"• Lemmatized: {results['stats']['unique_lemmatized']}"
    )
    add_text(story, stats_text)
    
    # Add EDA section
    add_heading(story, "Exploratory Data Analysis")
    
    add_heading(story, "Word Frequency Analysis")
    add_text(story, "The following histogram shows the most frequent words in the processed text:")
    if os.path.exists(results['histogram_path']):
        add_image_to_story(story, results['histogram_path'])
    
    # Add top words table
    top_words_data = []
    for word, freq in results['most_common'][:15]:
        top_words_data.append({'Word': word, 'Frequency': freq})
    top_words_df = pd.DataFrame(top_words_data)
    top_words_df.set_index('Word', inplace=True)
    add_statistics_table(story, top_words_df)
    
    add_heading(story, "Word Cloud Visualization")
    add_text(story, "The word cloud provides a visual summary of the most frequent terms, "
                    "with word size proportional to frequency:")
    if os.path.exists(results['wordcloud_path']):
        add_image_to_story(story, results['wordcloud_path'])
    
    # Add summary
    add_heading(story, "Summary")
    summary_text = (
        "Text preprocessing is a crucial step in natural language processing. The pipeline includes "
        "cleansing, tokenization, stop word removal, and either stemming or lemmatization. "
        "Lemmatization generally produces better results than stemming, though it's computationally "
        "more expensive. Exploratory data analysis through word frequencies and word clouds helps "
        "understand the main themes and characteristics of the text data."
    )
    add_text(story, summary_text)
    
    print("\nText analysis completed and added to report!")


