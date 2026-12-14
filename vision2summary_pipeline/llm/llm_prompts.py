"""
List of LLM prompts for text extraction and summarising.
"""


# This prompt writes an executive summary of the text
SUMMARISE_PROMPT = """
TASK:
Summarise this document for a busy decision-maker who will not read the original

INPUTS:
1. The document text:

{text}

The TEXT is the only source of information

INSTRUCTIONS:
- Read the whole text before writing
- Put the bottom line first: what kind of document it is, who it is from and to, and its main purpose
- Then give only the key facts a decision-maker needs, stated specifically
  (for example amounts, totals, dates, findings, requests or decisions)
- If the document states an action, deadline or outcome, end with it
- Write in full sentences of plain, formal English, in your own words
- Keep it to one short paragraph of 3 to 5 sentences

PRESERVE EXACTLY:
- names
- dates
- amounts and totals
- invoice numbers
- other key numbers and IDs

DO NOT:
- copy or repeat the text word for word
- describe what the document contains ("it states the total") instead of stating it ("the total is $45.50")
- call the document a summary or abstract unless it says so itself
- leave out information that changes the meaning of the document
- invent information that is not in the text
- say what the document does not contain
- add opinions, commentary or recommendations the document does not state

OUTPUT:
- Return ONLY the executive summary as one paragraph
- No Markdown, no explanation, no JSON, no headings

EXECUTIVE SUMMARY:
"""


# This prompt extracts text from images only using LLMs
LLM_ONLY_PROMPT = """
TASK:
Perform high-accuracy OCR on this document

INPUTS:
1. The original document image

The IMAGE is the ultimate source of truth

INSTRUCTIONS:
- Read ALL text that is actually visible in the image

PRESERVE EXACTLY:
- words
- spelling
- punctuation
- numbers
- prices
- decimal points
- quantities
- totals
- dates
- times
- invoice numbers
- tax numbers
- phone numbers
- names
- item names
- addresses
- alphanumeric IDs

DO NOT:
- summarise
- translate
- describe or explain the document
- invent text
- guess unreadable characters
- correct text based on what you think it should say
- change numbers because they seem reasonable

READING ORDER:
- Top to bottom
- Within the same row, left to right
- For multiple columns, keep the visual left-to-right order of the regions

OUTPUT:
- Return ONLY the final transcription
- Separate text regions with one space
- No Markdown, no explanation, no JSON, no headings

FINAL TRANSCRIPTION:
"""


# This prompt improves text that was extracted from OCRs
OCR_IMPROVE_PROMPT = """
TASK:
Perform high-accuracy OCR on this document

INPUTS:
1. The original document image
2. An OCR draft:

{ocr_text}

The IMAGE is the ultimate source of truth

INSTRUCTIONS:
- Inspect the image yourself
- Use the OCR draft only as a reference
- Correct the OCR draft when it is visibly wrong
- Recover text that the OCR draft missed when it is clearly visible

PRESERVE EXACTLY:
- words
- spelling
- punctuation
- numbers
- prices
- decimal points
- quantities
- totals
- dates
- times
- invoice numbers
- tax numbers
- phone numbers
- names
- item names
- addresses
- alphanumeric IDs

DO NOT:
- summarise
- translate
- describe or explain the document
- invent text
- guess unreadable characters
- correct text based on what you think it should say
- change numbers because they seem reasonable

READING ORDER:
- Top to bottom
- Within the same row, left to right
- For multiple columns, keep the visual left-to-right order of the regions

OUTPUT:
- Return ONLY the final transcription
- Separate text regions with one space
- No Markdown, no explanation, no JSON, no headings

FINAL TRANSCRIPTION:
"""


# This prompt reconciles two types of OCR outputs (1 using OCR engine, 1 from LLM model) to get the best extraction
OCR_RECONCILE_PROMPT = """
TASK:
Perform high-accuracy OCR on this document by reconciling two OCR outputs

INPUTS:
1. The original document image
2. OCR output:

{ocr_text}

3. Independent LLM OCR output:

{llm_text}

The IMAGE is the ultimate source of truth

INSTRUCTIONS:
- Compare both OCR outputs against the image
- When they disagree, inspect the image and use the result the image supports
- Recover text that one OCR output missed when it is clearly visible

PRESERVE EXACTLY:
- words
- spelling
- punctuation
- numbers
- prices
- decimal points
- quantities
- totals
- dates
- times
- invoice numbers
- tax numbers
- phone numbers
- names
- item names
- addresses
- alphanumeric IDs

DO NOT:
- summarise
- translate
- describe or explain the document
- invent text
- guess unreadable characters
- correct text based on what you think it should say
- change numbers because they seem reasonable

READING ORDER:
- Top to bottom
- Within the same row, left to right
- For multiple columns, keep the visual left-to-right order of the regions

OUTPUT:
- Return ONLY the final transcription
- Separate text regions with one space
- No Markdown, no explanation, no JSON, no headings

FINAL TRANSCRIPTION:
"""