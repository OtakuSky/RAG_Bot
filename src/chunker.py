"""
Hierarchical section/clause-based chunking for legal contracts.
Creates parent-child relationships: small child chunks for precise retrieval,
larger parent sections for full legal context. Includes semantic overlap and metadata injection.
"""

import re
from typing import List, Dict, Any

try:
    from config import CHUNK_MIN_CHARS, CHUNK_MAX_CHARS, HIERARCHICAL_CHILD_MAX_CHARS
except ImportError:
    CHUNK_MIN_CHARS = 50
    CHUNK_MAX_CHARS = 2400
    HIERARCHICAL_CHILD_MAX_CHARS = 400  # Child chunks for retrieval

# Overlap to ensure context isn't lost across chunk boundaries
CHUNK_OVERLAP = 100 

# Match lines that start with a number and period (section header)
SECTION_PATTERN = re.compile(r"^(\d+)\.\s+(.+)$", re.MULTILINE)

def chunk_document(raw_text: str, document_id: str, hierarchical: bool = True) -> List[Dict[str, Any]]:
    """
    Split a single document into hierarchical chunks (parent-child) with metadata.
    """
    chunks: List[Dict[str, Any]] = []
    lines = raw_text.split("\n")
    i = 0
    
    # Extract contract title if available (usually first line)
    contract_title = lines[0].strip() if lines else document_id
    
    # Skip leading title/boilerplate until we hit a section number
    while i < len(lines) and not SECTION_PATTERN.match(lines[i].strip()):
        i += 1
    
    while i < len(lines):
        line = lines[i]
        match = SECTION_PATTERN.match(line.strip())
        if match:
            section_num = match.group(1)
            section_title = match.group(2).strip()
            
            # Collect lines until next section or end
            block_lines = [line]
            i += 1
            while i < len(lines):
                if SECTION_PATTERN.match(lines[i].strip()):
                    break
                block_lines.append(lines[i])
                i += 1
            
            parent_raw = "\n".join(block_lines).strip()
            if not parent_raw:
                continue
            
            # --- METADATA INJECTION ---
            # Prepend the context to the parent text so the LLM synthesis agent sees it.
            context_header = f"[Document: {contract_title} | Section: {section_num}. {section_title}]\n"
            parent_text = context_header + parent_raw
            
            parent_chunk = {
                "text": parent_text,
                "document_id": document_id,
                "section_number": section_num,
                "section_title": section_title,
                "parent_text": "",  # Parents don't have parents
                "chunk_type": "parent",
            }
            
            if len(parent_raw) <= HIERARCHICAL_CHILD_MAX_CHARS:
                chunks.append(parent_chunk)
            else:
                child_chunks = _create_child_chunks(
                    parent_raw, document_id, section_num, section_title, contract_title, parent_text
                )
                chunks.extend(child_chunks)
            continue
        i += 1
    
    return chunks

def _create_child_chunks(
    parent_raw: str,
    document_id: str,
    section_number: str,
    section_title: str,
    contract_title: str,
    full_parent_text: str
) -> List[Dict[str, Any]]:
    """
    Split a parent section into smaller child chunks with overlap and metadata injection.
    """
    children = []
    paragraphs = parent_raw.split("\n\n")
    
    current_chunk_paras = []
    current_len = 0
    
    for idx, para in enumerate(paragraphs):
        para_len = len(para) + 2 
        
        if current_len + para_len > HIERARCHICAL_CHILD_MAX_CHARS and current_chunk_paras:
            # Finalize current chunk
            child_raw = "\n\n".join(current_chunk_paras)
            
            # --- METADATA INJECTION FOR EMBEDDING ---
            # This makes the vector search highly accurate
            child_text = f"[Source: {contract_title} - {section_number}. {section_title}]\n{child_raw}"
            
            children.append({
                "text": child_text,
                "document_id": document_id,
                "section_number": section_number,
                "section_title": section_title,
                "parent_text": full_parent_text, 
                "chunk_type": "child",
            })
            
            # Implement overlap: Keep the last paragraph of the previous chunk if it fits
            overlap_para = current_chunk_paras[-1]
            if len(overlap_para) <= CHUNK_OVERLAP:
                current_chunk_paras = [overlap_para, para]
                current_len = len(overlap_para) + 2 + para_len
            else:
                current_chunk_paras = [para]
                current_len = para_len
        else:
            current_chunk_paras.append(para)
            current_len += para_len
    
    # Add final chunk
    if current_chunk_paras:
        child_raw = "\n\n".join(current_chunk_paras)
        child_text = f"[Source: {contract_title} - {section_number}. {section_title}]\n{child_raw}"
        
        if len(child_raw) >= CHUNK_MIN_CHARS:
            children.append({
                "text": child_text,
                "document_id": document_id,
                "section_number": section_number,
                "section_title": section_title,
                "parent_text": full_parent_text,
                "chunk_type": "child",
            })
    
    return children

def chunk_all_documents(documents: List[tuple], hierarchical: bool = True) -> List[Dict[str, Any]]:
    all_chunks: List[Dict[str, Any]] = []
    for raw_text, doc_id in documents:
        all_chunks.extend(chunk_document(raw_text, doc_id, hierarchical=hierarchical))
    return all_chunks