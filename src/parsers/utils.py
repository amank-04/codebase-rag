from bs4 import BeautifulSoup, Comment


def sanitize_html_for_rag(raw_html: str) -> str:
    # Use lxml for high performance
    soup = BeautifulSoup(raw_html, "lxml")

    # remove SVG tags
    for svg in soup.find_all("svg"):
        svg.decompose()

    # remove all HTML comments
    for comment in soup.find_all(string=lambda text: isinstance(text, Comment)):
        comment.extract()

    cleaned_html = str(soup)

    return " ".join(cleaned_html.split())
