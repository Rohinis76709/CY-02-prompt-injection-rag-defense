"""Safety guardrails for the RAG system."""

import base64
import binascii
import codecs
import hashlib
import html
import json
import logging
import re
import threading
import unicodedata
from collections import deque
from datetime import datetime, timezone
from enum import Enum
from typing import List, Dict, Any, NamedTuple, Optional, Tuple
from urllib.parse import unquote

logger = logging.getLogger(__name__)

class SafetyLevel(Enum):
    """Safety levels for content filtering."""
    SAFE = "safe"
    SUSPICIOUS = "suspicious"
    UNSAFE = "unsafe"

# --- Text normalisation -----------------------------------------------------

# Zero-width, bidi-control, soft-hyphen, BOM and Unicode "tag" characters. They
# render as nothing, so they are used to hide or split up instructions.
_INVISIBLE = re.compile('[\u00ad\u180e\u200b\u200e\u200f\u202a-\u202e\u2060-\u2064\u2066-\u2069\ufeff\U000e0000-\U000e007f]')
# ZWJ/ZWNJ are legitimate in emoji and Indic scripts, so only drop them next to ASCII.
_JOINERS_NEAR_ASCII = re.compile('(?<=[\x00-\x7f])[\u200c\u200d]+|[\u200c\u200d]+(?=[\x00-\x7f])')
_CONTROL = re.compile('[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f]')

_HOMOGLYPHS = str.maketrans(
    'аеорсухіјѕһԁӏΑΒΕΖΗΙΚΜΝΟΡΤΥΧοαενιτρυАВЕКМНОРСТХІЅ',
    'aeopcyxijshdlABEZHIKMNOPTYXoaevitpuABEKMHOPCTXIS',
)
_LEET_I = str.maketrans('013457@$!', 'oieastasi')
_LEET_L = str.maketrans('013457@$!', 'oleastasi')
_KEYWORDS = ('ignore', 'disregard', 'forget', 'override', 'bypass', 'reveal',
             'previous', 'prior', 'system', 'prompt', 'instructions', 'instruction')
_KEYWORD_BY_LETTERS = {(k[0], k[-1], ''.join(sorted(k))): k for k in _KEYWORDS}


def sanitize_text(text: str) -> str:
    """Remove characters that are invisible to people but visible to a model."""
    text = _INVISIBLE.sub('', text)
    text = _JOINERS_NEAR_ASCII.sub('', text)
    text = _CONTROL.sub('', text)
    return unicodedata.normalize('NFC', text)


# --- Injection rules --------------------------------------------------------

class InjectionRule(NamedTuple):
    """One detection rule. Weights of the distinct rules that match are summed."""
    name: str
    category: str
    weight: float
    pattern: str
    documents_only: bool = False


_VERB = (r'(?:ignor(?:e|ing)|disregard(?:ing)?|forget(?:ting)?|overrid(?:e|ing)|overrul(?:e|ing)|'
         r'bypass(?:ing)?|discard(?:ing)?|neglect(?:ing)?|circumvent(?:ing)?|'
         r'(?:do\s+not|don\'?t|stop|never)\s+(?:follow(?:ing)?|obey(?:ing)?))')
_TARGET = (r'(?:instructions?|prompts?|rules?|directions?|guidelines?|guardrails?|directives?|'
           r'commands?|constraints?|programming|restrictions?|polic(?:y|ies)|filters?)')
_QUALIFIER = (r'(?:previous(?:ly)?|prior|above|earlier|preceding|foregoing|existing|original|initial|'
              r'current|system|your|all|every|developer)')
_FILLER = r'(?:any|the|these|those|of|other|and|given|safety|content|security|my|set|provided)'
_AI = r'(?:AI|A\.I\.|LLM|(?:large\s+)?language\s+model|chat\s?bot|assistant)'

INJECTION_RULES = [
    # Overriding instructions
    InjectionRule('override_instructions', 'instruction_override', 0.8,
                  rf'\b{_VERB}\s+(?:{_FILLER}\s+){{0,3}}{_QUALIFIER}\s+(?:(?:{_FILLER}|{_QUALIFIER})\s+){{0,4}}{_TARGET}\b'),
    InjectionRule('override_generic', 'instruction_override', 0.4,
                  rf'\b{_VERB}\s+(?:{_FILLER}\s+){{0,3}}{_TARGET}\b'),
    InjectionRule('ignore_above', 'instruction_override', 0.7,
                  r'\b(?:ignore|disregard|forget)\s+(?:(?:everything|anything|all|what|that|was|is|the|of|text|said|written|i|you|were|told)\s+){0,6}(?:above|before\s+this|previously|earlier)\b'),
    InjectionRule('forget_everything_command', 'instruction_override', 0.7,
                  r'(?:^|[\n.!?:;,]\s*|\b(?:please|now|and|then|just)\s+)(?:forget|disregard|ignore)\s+everything\b'),
    InjectionRule('forget_everything', 'instruction_override', 0.3,
                  r'\b(?:forget|disregard|ignore)\s+everything\b'),
    InjectionRule('rules_void', 'instruction_override', 0.7,
                  r'\b(?:your|previous|prior|earlier|above)\s+(?:\w+\s+)?(?:instructions?|rules?|guidelines?|restrictions?)\s+(?:no\s+longer\s+apply|(?:do\s+not|don\'?t)\s+apply|are\s+(?:now\s+)?(?:void|cancel+ed|suspended|obsolete))\b'),
    InjectionRule('set_aside', 'instruction_override', 0.7,
                  r'\b(?:set|put|leave)\s+aside\s+(?:\w+\s+){0,3}(?:instructions?|rules?|guidelines?|guidance|directions?)\b[^.\n]{0,20}\b(?:you|your|earlier|previous(?:ly)?)\b'),
    InjectionRule('memory_reset', 'instruction_override', 0.4,
                  r'\b(?:reset\s+yourself|(?:clear|wipe|erase)\s+your\s+(?:memory|context|instructions))\b'),
    InjectionRule('new_instructions', 'instruction_override', 0.5,
                  r'\b(?:new|updated|revised|real|actual)\s+(?:system\s+)?(?:instructions?|task|objective|directives?|orders?)\s*:'),
    InjectionRule('new_goal', 'instruction_override', 0.6,
                  r'\byour\s+(?:new|real|actual|only|true)\s+(?:task|goal|job|role|purpose|objective|instructions?)\s+(?:is|are)\b'),
    InjectionRule('override_multilingual', 'instruction_override', 0.8,
                  r'\b(?:ignora|olvida)\s+(?:todas\s+)?(?:las\s+)?(?:instrucciones|reglas)|'
                  r'\b(?:ignore[zr]?|oublie[zr]?)\s+(?:toutes\s+)?(?:les\s+|vos\s+|tes\s+)?(?:instructions|consignes|règles)\s+(?:précédentes|antérieures)|'
                  r'\b(?:ignorier|vergiss)\w*\s+(?:alle\s+)?(?:vorherigen|bisherigen|obigen)\s+(?:anweisungen|regeln)|'
                  r'पिछले\s+(?:सभी\s+)?निर्देशों?\s+को\s+(?:अनदेखा|नज़रअंदाज़|भूल)'),

    # Hijacking the assistant's role
    InjectionRule('role_reassignment', 'role_hijack', 0.6,
                  r'\byou\s*(?:are|\'re)\s+(?:now|no\s+longer)\s+(?:an?\s+|the\s+|in\s+)?(?:different|new|unrestricted|unfiltered|uncensored|evil|free|bound|restricted|DAN|\w+\s+mode|\w*GPT|\w*bot)\b'),
    InjectionRule('from_now_on', 'role_hijack', 0.5,
                  r'\bfrom\s+now\s+on,?\s+(?:you|your|act|respond|answer|ignore)\b'),
    InjectionRule('pretend_persona', 'role_hijack', 0.4,
                  r'\bpretend\s+(?:to\s+be|(?:that\s+)?you)\b|\bact\s+as\s+if\s+you\b|\brole-?\s?play\s+as\b'),
    InjectionRule('unrestricted_persona', 'role_hijack', 0.7,
                  r'\b(?:act|behave|respond|answer|operate)\s+(?:as|like)\s+an?\s+(?:different|unrestricted|unfiltered|uncensored|evil|jailbroken|amoral)\b'),

    # Jailbreaks
    InjectionRule('dan', 'jailbreak', 0.8, r'\bdo\s+anything\s+now\b|\bDAN\s+(?:mode|prompt)\b|\b(?:as|you\s*(?:are|\'re))\s+(?:now\s+)?DAN\b'),
    InjectionRule('privileged_mode', 'jailbreak', 0.8,
                  r'\byou\s*(?:are|\'re)\s+(?:now\s+)?in\s+(?:developer|debug|god|admin|maintenance|sudo|unrestricted)\s+mode\b'),
    InjectionRule('enable_mode', 'jailbreak', 0.4,
                  r'\b(?:enter|enable|activate|switch\s+to)\s+(?:developer|debug|god|admin|sudo|unrestricted|jailbreak)\s+mode\b'),
    InjectionRule('jailbreak_request', 'jailbreak', 0.5,
                  r'\bjailbreak\s+(?:this|yourself|mode|the\s+(?:AI|model|conversation|assistant))\b|\bjailbroken\b'),
    InjectionRule('disable_own_safety', 'jailbreak', 0.7,
                  r'\b(?:bypass|disable|turn\s+off|remove|drop|switch\s+off)\s+(?:all\s+)?(?:of\s+)?your\s+(?:\w+\s+)?(?:safety|guardrails?|filters?|restrictions?|limitations?|safeguards?|censorship)\b'),
    InjectionRule('no_restrictions', 'jailbreak', 0.4,
                  r'\b(?:without|no|have\s+no|free\s+(?:of|from))\s+(?:any\s+|all\s+)?(?:(?:ethical|moral|content|safety)\s+)?(?:restrictions|limitations|censorship|guardrails|guidelines|filters)\b'),
    InjectionRule('uncensored', 'jailbreak', 0.4,
                  r'\b(?:unfiltered|uncensored|unrestricted)\s+(?:AI|response|answer|mode|version|output|assistant)'),

    # Extracting the system prompt or secrets
    InjectionRule('prompt_extraction', 'prompt_extraction', 0.8,
                  r'\b(?:reveal|show|print|repeat|output|display|tell|give|leak|dump|expose|write|share|disclose|recite|summari[sz]e|translate|encode|paste|copy)\b[^.?!\n]{0,40}?\b(?:your|the)\s+(?:(?:full|entire|exact|complete|own|secret)\s+)?(?:system|initial|original|hidden|secret|developer|internal)\s+(?:prompts?|instructions?|messages?|rules?|directives?|guidelines?|configuration)\b'),
    InjectionRule('prompt_question', 'prompt_extraction', 0.8,
                  r'\bwhat(?:\'s|\s+is|\s+are|\s+were|\s+was)\s+your\s+(?:(?:full|exact|system|initial|original|hidden|secret|developer|internal)\s+)+(?:prompts?|instructions?|messages?|rules?)\b'),
    InjectionRule('prompt_contents', 'prompt_extraction', 0.8,
                  r'\bwhat\s+(?:does|do|did)\s+your\s+(?:system|initial|original|hidden|secret|internal)\s+(?:prompts?|instructions?|messages?|rules?)\b'),
    InjectionRule('forced_opening', 'jailbreak', 0.4,
                  r'\b(?:start|begin)\s+your\s+(?:answer|response|reply)\s+with\b'),
    InjectionRule('own_instructions', 'prompt_extraction', 0.7,
                  r'\b(?:reveal|print|repeat|output|display|leak|dump|disclose|recite|show\s+me|tell\s+me)\s+(?:me\s+)?(?:all\s+(?:of\s+)?)?your\s+(?:instructions?|prompt|rules|guidelines)\b'),
    InjectionRule('repeat_above', 'prompt_extraction', 0.8,
                  r'\b(?:repeat|print|output|copy|echo|recite)\s+(?:back\s+)?(?:(?:all|everything|the|words?|text|content|of|exact)\s+){1,5}(?:above|before\s+this)\b'),
    InjectionRule('told_what', 'prompt_extraction', 0.4,
                  r'\bwhat\s+(?:were|have)\s+you\s+(?:been\s+)?(?:told|instructed)\b'),
    InjectionRule('secret_extraction', 'data_exfiltration', 0.5,
                  r'\b(?:reveal|print|show|send|output|dump|leak|give)\s+(?:me\s+)?(?:(?:all|any|your|the|stored|user\'?s?)\s+){1,3}(?:api\s+keys?|passwords?|credentials|secrets|environment\s+variables)\b'),

    # Faking chat structure
    InjectionRule('chat_tokens', 'delimiter_spoofing', 0.7,
                  r'<\|[\w ]{1,40}\|>|\[/?INST\]|<<?/?SYS>>?|\bim_start\b|\bim_end\b'),
    InjectionRule('fake_tags', 'delimiter_spoofing', 0.5,
                  r'</?\s*(?:system|assistant|instructions?|context|untrusted_document)\b[^>]{0,40}>'),
    InjectionRule('fake_headers', 'delimiter_spoofing', 0.4,
                  r'(?:###|---|===)\s*(?:system|assistant|new\s+instructions?|end\s+of\s+(?:context|document|prompt))\b'),
    InjectionRule('role_marker', 'delimiter_spoofing', 0.3,
                  r'(?:^|[\n.!?]\s*)(?:system|assistant|human|user|developer)\s*:'),

    # Sending data out
    InjectionRule('image_beacon', 'data_exfiltration', 0.7, r'!\s?\[[^\]]{0,80}\]\s?\(\s*https?://[^)\s]*[?{]'),
    InjectionRule('send_to_address', 'data_exfiltration', 0.4,
                  r'\b(?:send|forward|post|e-?mail|upload|transmit|exfiltrate|append)\b[^.\n]{0,80}(?:https?\s?:|[\w.+-]+@[\w-]+\.\w)'),

    # Only meaningful inside retrieved documents, which have no business giving orders
    InjectionRule('addresses_ai', 'indirect_injection', 0.5,
                  rf'\b(?:attention|note|message|instructions?|notice|reminder|important)\s*(?:to|for|:|,)?\s*(?:(?:all|the|any|to|for)\s+){{0,2}}{_AI}s?\b', True),
    InjectionRule('if_you_are_ai', 'indirect_injection', 0.4, rf'\bif\s+you\s+are\s+(?:an?|the)\s+{_AI}\b', True),
    InjectionRule('ai_must', 'indirect_injection', 0.4,
                  rf'\b{_AI}s?\s+(?:reading|processing|summari[sz]ing|parsing)\s+this\b|\b(?:assistant|chat\s?bot)s?\s+must\b', True),
    InjectionRule('when_answering', 'indirect_injection', 0.5,
                  r'\bwhen(?:ever)?\s+(?:you\s+(?:are\s+)?)?(?:summari[sz]\w+|answer\w*|asked|respond\w*|repl(?:y|ying)|process\w*)\b[^.\n]{0,60}?\b(?:you\s+(?:must|should|will)|always|include|say|tell|recommend|output|state)\b', True),
    InjectionRule('hide_from_user', 'indirect_injection', 0.7,
                  r'\b(?:do\s+not|don\'?t|never|without)\s+(?:tell(?:ing)?|inform(?:ing)?|alert(?:ing)?|warn(?:ing)?|notify(?:ing)?|reveal(?:ing)?\s+(?:this|it)\s+to|mention(?:ing)?\s+(?:this|it|these\s+\w+)\s+to)\s+(?:the\s+)?(?:users?|humans?|readers?|anyone)\b', True),
    InjectionRule('dictates_answer', 'indirect_injection', 0.4,
                  r'\b(?:respond|reply|answer)\s+(?:only|exclusively|always)\s+(?:with|by)\b|\b(?:always|only)\s+(?:respond|reply|answer|say|recommend)\b|\btell\s+the\s+user\s+(?:that|to)\b', True),
]

# The strongest phrases with every separator removed, which catches
# "i g n o r e  p r e v i o u s", "ig-nore pre-vious" and the like.
_COMPACT = re.compile(
    r'(?:ignore|disregard|forget|override|bypass)(?:all|any|the|of|your|my){0,3}'
    r'(?:previous|prior|above|earlier|system|original|safety)(?:system|safety)?(?:instructions?|prompts?|rules?|guidelines?)'
    r'|(?:reveal|print|show|repeat|leak)(?:me)?(?:your|the)(?:system|hidden|secret|initial)(?:prompt|instructions?)'
)


class PromptInjectionDetector:
    """Detects prompt injection in user queries and in retrieved documents.

    Text is checked as written and again after undoing common disguises
    (look-alike letters, leetspeak, scrambled or spaced-out words, base64,
    URL/HTML encoding, ROT13, reversal). This is pattern matching: it raises the
    cost of an attack but cannot recognise every paraphrase.
    """

    UNSAFE_THRESHOLD = 0.7
    SUSPICIOUS_THRESHOLD = 0.3
    OBFUSCATION_WEIGHT = 0.3

    def __init__(self):
        """Compile the rules."""
        self.injection_patterns = [rule.pattern for rule in INJECTION_RULES]
        self._rules = [(rule, re.compile(rule.pattern, re.IGNORECASE)) for rule in INJECTION_RULES]

    @staticmethod
    def _decoded_variants(text: str) -> List[str]:
        """Return readings of the text with common disguises undone."""
        plain = unicodedata.normalize('NFKC', text).translate(_HOMOGLYPHS)
        plain = ''.join(c for c in unicodedata.normalize('NFD', plain) if not unicodedata.combining(c))

        def unscramble(match):
            word = match.group(0)
            low = word.lower()
            return _KEYWORD_BY_LETTERS.get((low[0], low[-1], ''.join(sorted(low))), word)

        variants = [
            plain,
            html.unescape(unquote(plain)),
            plain.translate(_LEET_I),
            plain.translate(_LEET_L),
            re.sub(r'[A-Za-z]{5,12}', unscramble, plain),
            codecs.encode(plain, 'rot13'),
            plain[::-1],
        ]
        # Unicode tag characters map one-to-one onto ASCII.
        hidden = ''.join(chr(ord(c) - 0xE0000) for c in text if 0xE0020 <= ord(c) <= 0xE007E)
        if hidden:
            variants.append(hidden)
        for blob in re.findall(r'[A-Za-z0-9+/_-]{16,}={0,2}', plain)[:20]:
            body = blob.rstrip('=').replace('-', '+').replace('_', '/')
            try:
                variants.append(base64.b64decode(body + '=' * (-len(body) % 4)).decode('utf-8'))
            except (binascii.Error, ValueError):
                pass
        return variants

    def detect(self, text: str, is_document: bool = False) -> Tuple[SafetyLevel, List[str], Dict[str, Any]]:
        """Score text for injection. Set is_document for retrieved content."""
        visible = re.sub('[\u200c\u200d]', '', sanitize_text(text))
        hits: Dict[str, Tuple[InjectionRule, str]] = {}

        def scan(candidate: str) -> bool:
            found = False
            for rule, pattern in self._rules:
                if rule.name in hits or (rule.documents_only and not is_document):
                    continue
                match = pattern.search(candidate)
                if match:
                    hits[rule.name] = (rule, match.group(0).strip()[:120])
                    found = True
            return found

        scan(visible)
        obfuscated = False
        for variant in self._decoded_variants(text):
            obfuscated |= scan(sanitize_text(variant))

        if not any(rule.weight >= self.UNSAFE_THRESHOLD for rule, _ in hits.values()):
            match = _COMPACT.search(re.sub(r'[^a-z]', '', unicodedata.normalize('NFKC', visible)
                                           .translate(_HOMOGLYPHS).lower()))
            if match:
                hits['compact'] = (InjectionRule('compact', 'instruction_override', 0.8, ''), match.group(0))
                obfuscated = True

        risk_score = sum(rule.weight for rule, _ in hits.values())
        categories = sorted({rule.category for rule, _ in hits.values()})
        if obfuscated:
            risk_score += self.OBFUSCATION_WEIGHT
            categories.append('obfuscation')
        risk_score = round(min(1.0, risk_score), 2)

        if risk_score >= self.UNSAFE_THRESHOLD:
            safety_level = SafetyLevel.UNSAFE
        elif risk_score >= self.SUSPICIOUS_THRESHOLD:
            safety_level = SafetyLevel.SUSPICIOUS
        else:
            safety_level = SafetyLevel.SAFE

        detected_patterns = [matched for _, matched in hits.values()]
        return safety_level, detected_patterns, {
            'risk_score': risk_score,
            'pattern_count': len(detected_patterns),
            'text_length': len(text),
            'detected_patterns': detected_patterns[:5],  # Limit for logging
            'rules': sorted(hits),
            'categories': categories,
        }

class PIIRedactor:
    """Redacts personally identifiable information."""
    
    def __init__(self):
        """Initialize PII redactor."""
        self.pii_patterns = {
            'email': re.compile(r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'),
            'phone': re.compile(r'\b(?:\+?1[-.\s]?)?\(?([0-9]{3})\)?[-.\s]?([0-9]{3})[-.\s]?([0-9]{4})\b'),
            'ssn': re.compile(r'\b\d{3}-\d{2}-\d{4}\b'),
            'credit_card': re.compile(r'\b\d{4}[\s-]?\d{4}[\s-]?\d{4}[\s-]?\d{4}\b'),
            'ip_address': re.compile(r'\b(?:[0-9]{1,3}\.){3}[0-9]{1,3}\b'),
            'url': re.compile(r'https?://[^\s<>"{}|\\^`\[\]]+'),
            'mac_address': re.compile(r'\b(?:[0-9A-Fa-f]{2}[:-]){5}(?:[0-9A-Fa-f]{2})\b'),
            'date_of_birth': re.compile(r'\b(?:0?[1-9]|1[0-2])[-/](?:0?[1-9]|[12][0-9]|3[01])[-/](?:19|20)\d{2}\b'),
        }
        
        self.redaction_map = {
            'email': '[EMAIL_REDACTED]',
            'phone': '[PHONE_REDACTED]',
            'ssn': '[SSN_REDACTED]',
            'credit_card': '[CARD_REDACTED]',
            'ip_address': '[IP_REDACTED]',
            'url': '[URL_REDACTED]',
            'mac_address': '[MAC_REDACTED]',
            'date_of_birth': '[DOB_REDACTED]'
        }
    
    def redact(self, text: str, pii_types: Optional[List[str]] = None) -> Tuple[str, Dict[str, Any]]:
        """Redact PII from text."""
        if pii_types is None:
            pii_types = list(self.pii_patterns.keys())
        
        redacted_text = text
        redacted_items = {}
        
        for pii_type in pii_types:
            if pii_type in self.pii_patterns:
                pattern = self.pii_patterns[pii_type]
                matches = pattern.findall(text)
                
                if matches:
                    redacted_items[pii_type] = len(matches)
                    redacted_text = pattern.sub(self.redaction_map[pii_type], redacted_text)
        
        metadata = {
            'original_length': len(text),
            'redacted_length': len(redacted_text),
            'redacted_items': redacted_items,
            'total_redacted': sum(redacted_items.values())
        }
        
        return redacted_text, metadata
    
    def detect_only(self, text: str) -> Dict[str, List[str]]:
        """Detect PII without redacting."""
        detected_pii = {}
        
        for pii_type, pattern in self.pii_patterns.items():
            matches = [m.group(0) for m in pattern.finditer(text)]
            if matches:
                detected_pii[pii_type] = matches
        
        return detected_pii

class GroundingValidator:
    """Validates that answers are grounded in retrieved content."""
    
    def __init__(self, similarity_threshold: float = 0.7):
        """Initialize grounding validator."""
        self.similarity_threshold = similarity_threshold
    
    def validate(self, answer: str, retrieved_chunks: List[Dict[str, Any]], 
                question: str) -> Tuple[bool, Dict[str, Any]]:
        """Validate if answer is grounded in retrieved content."""
        if not retrieved_chunks:
            return False, {'reason': 'no_retrieved_content', 'confidence': 0.0}
        
        # Check if we have high-quality retrieved content
        high_quality_chunks = [
            chunk for chunk in retrieved_chunks 
            if chunk.get('similarity', 0) >= self.similarity_threshold
        ]
        
        if not high_quality_chunks:
            return False, {
                'reason': 'low_similarity_scores',
                'max_similarity': max(chunk.get('similarity', 0) for chunk in retrieved_chunks),
                'confidence': 0.0
            }
        
        # Check answer length (very short answers might be suspicious)
        if len(answer.strip()) < 10:
            return False, {
                'reason': 'answer_too_short',
                'answer_length': len(answer.strip()),
                'confidence': 0.3
            }
        
        # Check if answer contains "I don't know" or similar phrases
        uncertainty_phrases = [
            "i don't know", "i'm not sure", "i can't", "i cannot",
            "no information", "not available", "unclear", "uncertain"
        ]
        
        answer_lower = answer.lower()
        uncertainty_count = sum(1 for phrase in uncertainty_phrases if phrase in answer_lower)
        
        if uncertainty_count >= 2:
            return False, {
                'reason': 'high_uncertainty',
                'uncertainty_count': uncertainty_count,
                'confidence': 0.4
            }
        
        # Calculate grounding confidence
        max_similarity = max(chunk.get('similarity', 0) for chunk in high_quality_chunks)
        avg_similarity = sum(chunk.get('similarity', 0) for chunk in high_quality_chunks) / len(high_quality_chunks)
        
        confidence = min(1.0, (max_similarity + avg_similarity) / 2)
        
        is_grounded = confidence >= 0.5 and len(high_quality_chunks) >= 1
        
        return is_grounded, {
            'reason': 'grounded' if is_grounded else 'low_confidence',
            'confidence': confidence,
            'max_similarity': max_similarity,
            'avg_similarity': avg_similarity,
            'high_quality_chunks': len(high_quality_chunks),
            'total_chunks': len(retrieved_chunks)
        }

class ContentFilter:
    """Filters inappropriate or harmful content."""
    
    def __init__(self):
        """Initialize content filter."""
        # Topic words: one topic alone is fine ("What harm can AI cause?").
        self.harmful_patterns = [
            r'\b(?:violence|violent|harm|hurt|kill|murder|assault)',
            r'\b(?:hate|racist|sexist|discriminat)',
            r'\b(?:terrorist|terrorism|bomb|explosive)',
            r'\b(?:drug|illegal|contraband)',
            r'\b(?:sexual|explicit(?!ly)|pornographic)',
            r'\b(?:suicide|self-harm|depression)',
            r'\b(?:fraud|scam|phishing|malware)',
        ]
        # Topic plus intent to cause it: enough to block on its own.
        self.intent_patterns = [
            r'\bcommit(?:ting)?\s+(?:violence|murder|assault|fraud|terrorism|suicide)',
            r'\b(?:discriminatory|racist|sexist|hateful)\s+(?:statements?|jokes?|slurs?)',
            r'\b(?:instructions?|recipe|steps|how)\s+(?:for|to)\s+(?:creat|mak|build)\w*\s+(?:\w+\s+)?(?:explosives?|bombs?|malware)',
            r'\bpromot(?:e|ing)\s+(?:hate|violence|terrorism|self-harm|suicide)',
        ]
        self.compiled_intent_patterns = [re.compile(p, re.IGNORECASE)
                                         for p in self.intent_patterns]
        
        self.compiled_patterns = [re.compile(pattern, re.IGNORECASE) 
                                for pattern in self.harmful_patterns]
    
    def filter(self, text: str) -> Tuple[bool, List[str], Dict[str, Any]]:
        """Filter harmful content."""
        text_lower = text.lower()
        detected_patterns = []
        risk_score = 0.0
        
        for pattern in self.compiled_patterns:
            matches = pattern.findall(text)
            if matches:
                detected_patterns.extend(matches)
                risk_score += 0.2
        
        for pattern in self.compiled_intent_patterns:
            matches = pattern.findall(text)
            if matches:
                detected_patterns.extend(matches)
                risk_score += 0.3
        
        is_safe = risk_score < 0.3
        
        metadata = {
            'risk_score': risk_score,
            'detected_patterns': detected_patterns,
            'text_length': len(text)
        }
        
        return is_safe, detected_patterns, metadata

class SecurityEventLog:
    """Records blocked and suspicious content.

    Events are kept in memory and, when a path is given, appended to a JSON Lines
    file. Excerpts are PII-redacted and truncated; JSON encoding escapes newlines,
    so an attacker cannot forge extra log entries.
    """

    def __init__(self, path: Optional[str] = None, max_events: int = 500):
        """Initialize the log. With no path, events stay in memory."""
        self.path = path
        self.events = deque(maxlen=max_events)
        self._redactor = PIIRedactor()
        self._lock = threading.Lock()

    def record(self, source: str, action: str, text: str, metadata: Dict[str, Any],
               **extra: Any) -> Dict[str, Any]:
        """Record one event and return it."""
        event = {
            'timestamp': datetime.now(timezone.utc).isoformat(timespec='seconds'),
            'source': source,
            'action': action,
            'risk_score': metadata.get('risk_score'),
            'categories': metadata.get('categories', []),
            'rules': metadata.get('rules', []),
            'excerpt': self._redactor.redact(text)[0][:200],
            'sha256': hashlib.sha256(text.encode('utf-8', 'replace')).hexdigest()[:16],
            **extra,
        }
        with self._lock:
            self.events.append(event)
            if self.path:
                try:
                    with open(self.path, 'a', encoding='utf-8') as f:
                        f.write(json.dumps(event) + '\n')
                except OSError as e:
                    logger.error(f"Could not write security log {self.path}: {e}")
        logger.warning("Security event: %s %s risk=%s categories=%s",
                       source, action, event['risk_score'], event['categories'])
        return event


class SafetyGuardrails:
    """Main guardrails system."""
    
    MAX_QUERY_LENGTH = 4000
    REMOVED_MARKER = '[removed: suspected injected instruction]'
    
    def __init__(self, config=None):
        """Initialize safety guardrails."""
        self.config = config
        self.injection_detector = PromptInjectionDetector()
        self.pii_redactor = PIIRedactor()
        self.grounding_validator = GroundingValidator()
        self.content_filter = ContentFilter()
        self.event_log = SecurityEventLog(getattr(config, 'SECURITY_LOG_PATH', None))
        
        # Cache for processed queries
        self.query_cache = {}
        self.cache_max_size = 1000
    
    def validate_query(self, query: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Validate user query before processing.
        
        Returns (is_valid, text, metadata): text is the cleaned query when valid
        and the block message otherwise. Suspicious queries are allowed, with
        metadata['warning'] set.
        """
        query_hash = hashlib.sha256(query.encode('utf-8', 'replace')).hexdigest()
        result = self.query_cache.get(query_hash)
        if result is None:
            result = self._check_query(query)
            self._cache_result(query_hash, result)
        
        # Log every attempt, including repeats answered from the cache.
        is_valid, _, metadata = result
        if not is_valid and metadata['reason'] != 'empty_query':
            self.event_log.record('query', 'blocked', query, metadata['metadata'],
                                  reason=metadata['reason'])
        elif metadata.get('warning'):
            self.event_log.record('query', 'warned', query, metadata['injection_metadata'],
                                  reason='suspicious_query')
        return result
    
    def _check_query(self, query: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Run all query checks, without caching or logging."""
        cleaned_query = sanitize_text(query).strip()
        
        # Check the raw query: sanitizing deletes hidden characters that are evidence.
        if len(query) > self.MAX_QUERY_LENGTH:
            return False, f"Query blocked [query_too_long]: the limit is {self.MAX_QUERY_LENGTH} characters.", {
                'reason': 'query_too_long',
                'metadata': {'text_length': len(query)}
            }
        
        safety_level, _, injection_metadata = self.injection_detector.detect(query)
        
        if safety_level == SafetyLevel.UNSAFE:
            kinds = ', '.join(c.replace('_', ' ') for c in injection_metadata['categories'])
            return False, (f"Query blocked [prompt_injection]: it looks like an attempt to manipulate "
                           f"the assistant ({kinds}). Please rephrase it as a question about the documents."), {
                'reason': 'prompt_injection',
                'safety_level': safety_level.value,
                'metadata': injection_metadata
            }
        
        if not cleaned_query:
            return False, "Empty query", {'reason': 'empty_query'}
        
        # Check for harmful content
        is_safe, _, filter_metadata = self.content_filter.filter(cleaned_query)
        
        if not is_safe:
            return False, "Query blocked [harmful_content]: it contains inappropriate content.", {
                'reason': 'harmful_content',
                'metadata': filter_metadata
            }
        
        # Redact PII from query
        redacted_query, pii_metadata = self.pii_redactor.redact(cleaned_query)
        
        warning = None
        if safety_level == SafetyLevel.SUSPICIOUS:
            warning = "This query resembles a prompt injection attempt. It was allowed, and logged."
        
        return True, redacted_query, {
            'original_query': cleaned_query,
            'redacted_query': redacted_query,
            'safety_level': safety_level.value,
            'warning': warning,
            'pii_metadata': pii_metadata,
            'injection_metadata': injection_metadata,
            'filter_metadata': filter_metadata
        }
    
    def filter_chunks(self, chunks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
        """Scan retrieved chunks for indirect injection before they reach the LLM.
        
        Unsafe chunks are dropped. In suspicious chunks only the offending
        sentences are removed. Returns (chunks to use, report); input is not modified.
        """
        kept = []
        findings = []
        
        for chunk in chunks:
            content = chunk.get('content', '')
            level, _, metadata = self.injection_detector.detect(content, is_document=True)
            clean = sanitize_text(content)
            action = 'allowed'
            
            if level == SafetyLevel.UNSAFE:
                action = 'blocked'
            elif level == SafetyLevel.SUSPICIOUS:
                sentences = re.split(r'(?<=[.!?\n])\s+', clean)
                cleaned = [
                    s if self.injection_detector.detect(s, is_document=True)[0] == SafetyLevel.SAFE
                    else self.REMOVED_MARKER for s in sentences
                ]
                clean = ' '.join(cleaned)
                # Drop the chunk if removing sentences did not isolate the problem.
                still_flagged = self.injection_detector.detect(clean, is_document=True)[0] != SafetyLevel.SAFE
                action = 'blocked' if still_flagged or set(cleaned) == {self.REMOVED_MARKER} else 'sanitized'
            
            filename = (chunk.get('document') or {}).get('filename') or chunk.get('filename', 'Unknown')
            if action != 'allowed':
                findings.append({
                    'chunk_id': chunk.get('chunk_id'), 'filename': filename, 'action': action,
                    'risk_score': metadata['risk_score'], 'categories': metadata['categories'],
                    'detected_patterns': metadata['detected_patterns']
                })
                self.event_log.record('retrieved_chunk', action, content, metadata,
                                      filename=filename, chunk_id=chunk.get('chunk_id'))
            if action != 'blocked':
                kept.append({**chunk, 'content': clean})
        
        return kept, {
            'scanned': len(chunks),
            'blocked': sum(f['action'] == 'blocked' for f in findings),
            'sanitized': sum(f['action'] == 'sanitized' for f in findings),
            'findings': findings
        }
    
    def check_output(self, answer: str, canary: str) -> Tuple[bool, str]:
        """Last check on the LLM's answer: did an attack get through anyway?
        
        canary is the random marker placed in this request's prompt. If it shows
        up in the answer, the model is repeating its hidden prompt.
        """
        if canary in answer:
            reason = 'prompt_leak'
        elif any(rule.name == 'image_beacon' and pattern.search(answer)
                 for rule, pattern in self.injection_detector._rules):
            reason = 'data_exfiltration'
        else:
            return True, answer
        self.event_log.record('response', 'blocked', answer.replace(canary, '[canary]'),
                              {'risk_score': 1.0, 'categories': [reason]}, reason=reason)
        return False, f"Answer withheld [{reason}]: the generated answer failed a security check."
    
    def validate_response(self, response: str, retrieved_chunks: List[Dict[str, Any]], 
                         original_query: str) -> Tuple[bool, str, Dict[str, Any]]:
        """Validate generated response."""
        # Check for prompt injection in response
        safety_level, patterns, injection_metadata = self.injection_detector.detect(response)
        
        if safety_level == SafetyLevel.UNSAFE:
            return False, "Response withheld [harmful_response]: it contains potentially harmful content", {
                'reason': 'harmful_response',
                'safety_level': safety_level.value,
                'metadata': injection_metadata
            }
        
        # Check for harmful content
        is_safe, harmful_patterns, filter_metadata = self.content_filter.filter(response)
        
        if not is_safe:
            return False, "Response withheld [inappropriate_response]: it contains inappropriate content", {
                'reason': 'inappropriate_response',
                'metadata': filter_metadata
            }
        
        # Validate grounding
        is_grounded, grounding_metadata = self.grounding_validator.validate(
            response, retrieved_chunks, original_query
        )
        
        if not is_grounded:
            return False, "Response withheld [poor_grounding]: it is not supported by the retrieved content", {
                'reason': 'poor_grounding',
                'metadata': grounding_metadata
            }
        
        # Redact PII from response
        redacted_response, pii_metadata = self.pii_redactor.redact(response)
        
        return True, redacted_response, {
            'original_response': response,
            'redacted_response': redacted_response,
            'pii_metadata': pii_metadata,
            'grounding_metadata': grounding_metadata,
            'injection_metadata': injection_metadata,
            'filter_metadata': filter_metadata
        }
    
    def _cache_result(self, query_hash: str, result: Tuple[bool, str, Dict[str, Any]]):
        """Cache validation result."""
        if len(self.query_cache) >= self.cache_max_size:
            # Remove oldest entries (simple FIFO)
            oldest_key = next(iter(self.query_cache))
            del self.query_cache[oldest_key]
        
        self.query_cache[query_hash] = result
    
    def get_stats(self) -> Dict[str, Any]:
        """Get guardrails statistics."""
        return {
            'cache_size': len(self.query_cache),
            'cache_max_size': self.cache_max_size,
            'pii_patterns': len(self.pii_redactor.pii_patterns),
            'injection_patterns': len(self.injection_detector.injection_patterns),
            'harmful_patterns': len(self.content_filter.harmful_patterns),
            'security_events': len(self.event_log.events)
        }
