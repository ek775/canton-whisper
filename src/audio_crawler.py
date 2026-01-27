"""
Web crawler module for dynamically finding and downloading audio files from web pages.
Supports both static HTML and JavaScript-rendered content.
"""

import requests
from typing import Dict, Any, Optional, List
from bs4 import BeautifulSoup
from urllib.parse import urljoin
from selenium import webdriver
from selenium.webdriver.common.by import By
from selenium.webdriver.support.ui import WebDriverWait
from selenium.webdriver.support import expected_conditions as EC
from selenium.webdriver.chrome.options import Options

# Supported audio file extensions
AUDIO_EXTENSIONS = ('.mp3', '.wav', '.flac', '.m4a', '.ogg', '.opus', '.aac', '.wma')

# Domains that frequently require JavaScript rendering
JS_REQUIRED_DOMAINS = ['bilibili.com', 'youtube.com', 'youku.com', 'tudou.com']


def extract_audio_links_from_html(html_content: str, base_url: str) -> List[str]:
    """
    Parses HTML content and extracts audio file links.
    Args:
        html_content (str): HTML page content.
        base_url (str): Base URL for resolving relative links.
    Returns:
        List[str]: A list of absolute audio file URLs found in the HTML.
    """
    soup = BeautifulSoup(html_content, 'html.parser')
    audio_links = []
    
    # Search for audio tags
    for audio_tag in soup.find_all('audio'):
        for source_tag in audio_tag.find_all('source'):
            src = source_tag.get('src')
            if src:
                audio_links.append(urljoin(base_url, src))
    
    # Search for direct links to audio files
    for link in soup.find_all('a', href=True):
        href = link['href']
        if href.lower().endswith(AUDIO_EXTENSIONS):
            audio_links.append(urljoin(base_url, href))
    
    # Search for src attributes in various elements (data attributes, iframes, etc.)
    for elem in soup.find_all(True):  # Find all elements
        for attr_name in ['src', 'data-src', 'data-url', 'href']:
            attr_value = elem.get(attr_name)
            if attr_value and isinstance(attr_value, str):
                if attr_value.lower().endswith(AUDIO_EXTENSIONS):
                    audio_links.append(urljoin(base_url, attr_value))
    
    return list(set(audio_links))  # Remove duplicates


def is_html_response(response: requests.Response) -> bool:
    """
    Checks if the response content is HTML based on Content-Type header.
    Args:
        response: The HTTP response object.
    Returns:
        bool: True if the response is HTML, False otherwise.
    """
    content_type = response.headers.get('content-type', '').lower()
    return 'text/html' in content_type or 'application/xhtml' in content_type


def requires_javascript_rendering(url: str) -> bool:
    """
    Checks if a URL is from a domain that requires JavaScript rendering.
    Args:
        url (str): The URL to check.
    Returns:
        bool: True if the domain requires JavaScript rendering.
    """
    return any(domain in url.lower() for domain in JS_REQUIRED_DOMAINS)


def get_page_with_selenium(url: str, timeout: int = 15) -> Optional[str]:
    """
    Fetches a page using Selenium and waits for JavaScript to render.
    Args:
        url (str): The URL to fetch.
        timeout (int): Maximum time to wait for page to load.
    Returns:
        str: The rendered HTML content, or None if failed.
    """
    chrome_options = Options()
    chrome_options.add_argument("--headless")
    chrome_options.add_argument("--no-sandbox")
    chrome_options.add_argument("--disable-dev-shm-usage")
    chrome_options.add_argument("--disable-gpu")
    chrome_options.add_argument("user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36")
    
    driver = None
    try:
        driver = webdriver.Chrome(options=chrome_options)
        driver.set_page_load_timeout(timeout)
        driver.get(url)
        
        # Wait for common audio/media elements to be present
        try:
            WebDriverWait(driver, timeout).until(
                lambda d: d.find_elements(By.TAG_NAME, "audio") or 
                          d.find_elements(By.TAG_NAME, "video") or
                          d.find_elements(By.CSS_SELECTOR, "[src*='.mp3'], [src*='.wav'], [src*='.m4a']") or
                          len(d.find_elements(By.TAG_NAME, "a")) > 0
            )
        except:
            # Page loaded but media elements may not be present, continue anyway
            pass
        
        return driver.page_source
    except Exception as e:
        print(f"  Selenium error: {e}")
        return None
    finally:
        if driver:
            driver.quit()


def download_audio_from_links(audio_links: List[str], timeout: int = 10) -> Optional[bytes]:
    """
    Attempts to download audio from a list of links.
    Args:
        audio_links (List[str]): List of audio file URLs to try.
        timeout (int): Timeout for each download attempt.
    Returns:
        bytes: Audio content if successful, None otherwise.
    """
    for audio_link in audio_links:
        try:
            audio_response = requests.get(audio_link, timeout=timeout)
            if audio_response.status_code == 200:
                # Verify it's actually audio content
                content_type = audio_response.headers.get('content-type', '').lower()
                if 'audio' in content_type or len(audio_response.content) > 1000:
                    return audio_response.content
        except Exception as e:
            continue
    
    return None


def crawl_for_audio(url: str, use_selenium: bool = False) -> Optional[bytes]:
    """
    Main crawling function that finds and downloads audio from a URL.
    Tries standard requests first, then Selenium if needed.
    
    Args:
        url (str): The URL to crawl for audio.
        use_selenium (bool): Force use of Selenium (useful for testing).
    Returns:
        bytes: Audio file content if found, None otherwise.
    """
    
    # Try standard requests first (faster)
    if not use_selenium:
        try:
            response = requests.get(url, timeout=10)
            if response.status_code != 200:
                return None
            
            # If it's directly an audio file, return it
            if not is_html_response(response):
                return response.content
            
            # Parse HTML and extract audio links
            audio_links = extract_audio_links_from_html(response.text, url)
            
            if audio_links:
                audio_content = download_audio_from_links(audio_links)
                if audio_content:
                    return audio_content
        
        except Exception as e:
            pass
    
    # Fall back to Selenium for JS-heavy sites or if standard requests failed
    if requires_javascript_rendering(url) or use_selenium:
        print(f"  Attempting Selenium for {url}...")
        html_content = get_page_with_selenium(url)
        
        if html_content:
            audio_links = extract_audio_links_from_html(html_content, url)
            
            if audio_links:
                audio_content = download_audio_from_links(audio_links)
                if audio_content:
                    return audio_content
    
    return None


if __name__ == "__main__":
    """
    Example usage of the crawler.
    """
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python audio_crawler.py <url> [--selenium]")
        sys.exit(1)
    
    url = sys.argv[1]
    use_selenium = "--selenium" in sys.argv
    
    print(f"Crawling {url}...")
    result = crawl_for_audio(url, use_selenium=use_selenium)
    
    if result:
        print(f"Successfully downloaded {len(result)} bytes of audio")
    else:
        print("Failed to find audio")
