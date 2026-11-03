"""
Safe markdown rendering for advisor answers.

The LLM output is untrusted: it is rendered with `markdown` and then passed
through an nh3 allow-list, so no links, images, scripts or event attributes
survive.
"""

import re

import markdown
import nh3

ALLOWED_TAGS = {
    'p', 'br', 'strong', 'em', 'ul', 'ol', 'li', 'table', 'thead', 'tbody',
    'tr', 'th', 'td', 'code', 'pre', 'h3', 'h4', 'blockquote',
}

_BULLET_RE = re.compile(r'[-*+] ')
_NUMBER_RE = re.compile(r'\d+[.)] ')
_START_RE = re.compile(r'(?:- |\d+\. )')


def _normalize_lists(text):
    """
    Make the model's list formatting something python-markdown understands:

    - A list that follows a text line gets a blank line before it.
    - Nested items and continuation lines indented by 2-3 spaces (or any
      non-multiple of 4) are moved to the next multiple of 4, which the library
      needs to treat them as nested instead of flattening them.
    - A bullet list followed by a numbered list (or the reverse) at the top level
      is split with a comment line (removed later by nh3) so they stay two lists.
      Nested items never trigger that split, so a numbered list keeps counting
      after a nested bullet.
    """
    out = []
    in_list = False        # inside a top-level list item (including its nested lines)
    last_top = None        # 'b' / 'n' for the last top-level list item, None after other text
    prev_blank = True
    for line in text.split('\n'):
        if not line.strip():
            out.append(line)
            prev_blank = True
            continue

        stripped = line.lstrip(' ')
        indent = len(line) - len(stripped)

        if indent > 0:
            if in_list and indent % 4:
                line = ' ' * (4 * -(-indent // 4)) + stripped
            out.append(line)
            prev_blank = False
            continue

        kind = 'b' if _BULLET_RE.match(line) else 'n' if _NUMBER_RE.match(line) else None
        if kind and _START_RE.match(line):
            if last_top is None and not prev_blank:
                out.append('')                      # text line directly before the list
            elif last_top is not None and last_top != kind:
                out.extend(['', '<!-- -->', ''])   # bullet list <-> numbered list
            last_top = kind
            in_list = True
        elif kind:
            last_top = kind
            in_list = True
        else:
            last_top = None
            in_list = False
        out.append(line)
        prev_blank = False
    return '\n'.join(out)


def render_answer_html(text):
    html = markdown.markdown(_normalize_lists(text), extensions=['tables', 'nl2br'])
    return nh3.clean(html, tags=ALLOWED_TAGS, attributes={}, url_schemes=set(), link_rel=None)
