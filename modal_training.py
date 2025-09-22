"""
Modal-based training and inference for ExpressMe
Serverless GPU infrastructure for personalized email generation
"""
import modal
import os
import json
import time
import re
import torch
from pathlib import Path
from typing import List, Dict, Any, Optional

# Create Modal app
app = modal.App("expressme-training")

# Define the Docker image with all ML dependencies
training_image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands("apt-get update && apt-get install -y git")
    .pip_install(
        "torch",
        "transformers", 
        "peft",
        "accelerate",
        "datasets",
        "tqdm",
        "numpy",
        "bitsandbytes",  # For 4-bit quantization
    )
)

# Define image for email extraction with Gmail dependencies and LLM
extraction_image = (
    modal.Image.debian_slim(python_version="3.11")
    .run_commands("apt-get update && apt-get install -y git")
    .pip_install(
        # Gmail dependencies
        "google-api-python-client",
        "google-auth-oauthlib", 
        "google-auth-httplib2",
        "langdetect",
        # ML dependencies
        "torch",
        "transformers", 
        "peft",
        "accelerate",
        "datasets",
        "tqdm",
        "numpy",
        "bitsandbytes",
    )
)

# Mount for sharing model cache between functions
model_cache = modal.Volume.from_name("expressme-model-cache", create_if_missing=True)


def generate_prompt_for_email(email_body: str, subject: str, model, tokenizer) -> str:
    """
    Use an LLM to generate a better matching prompt for an email
    This creates more diverse and natural training data
    """
    
    try:
        # Create a proper Phi-3 chat format prompt
        email_preview = email_body[:400] if len(email_body) > 400 else email_body
        
        # Use Phi-3's chat template format
        prompt = f"""<|system|>
You are an assistant that creates natural instructions for email writing. Given an email, generate a natural instruction that someone might give to produce that email. Keep it under 25 words, complete the full thought, and make it sound like something a real person would say.

Examples:
- "Draft an email rescheduling our Tuesday meeting"
- "Write a follow-up about the project proposal"  
- "Compose a thank you note for the team"
- "Send an update request about the budget"
<|end|>
<|user|>
Create a natural instruction for this email:

Subject: {subject}
Content: {email_preview}

Generate only the instruction, nothing else:<|end|>
<|assistant|>"""
        
        # Tokenize and generate
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        inputs = {k: v.cuda() for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=50,
                temperature=0.7,
                do_sample=True,
                top_p=0.85,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                repetition_penalty=1.1,
                use_cache=False,
                past_key_values=None
            )
        
        # Extract just the generated instruction
        generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract the assistant's response from Phi-3 format
        if "<|assistant|>" in generated:
            instruction = generated.split("<|assistant|>")[-1].strip()
        elif "Generate only the instruction, nothing else:" in generated:
            instruction = generated.split("Generate only the instruction, nothing else:")[-1].strip()
        else:
            instruction = generated.strip()
        
        # Clean up the instruction
        instruction = instruction.split("\n")[0].strip()
        instruction = instruction.replace('"', '').replace("'", "").strip()
        
        # Remove any trailing tokens
        for token in ["<|end|>", "<|user|>", "<|system|>"]:
            if token in instruction:
                instruction = instruction.split(token)[0].strip()
        
        # Fallback to template if generation failed
        if not instruction or len(instruction) < 10:
            instruction = f"Write an email about {subject}"
        
        return instruction
        
    except Exception as e:
        # Fallback on error
        return f"Write an email about {subject}"


def clean_email_content(body: str) -> str:
    """
    Clean email content using proper email parsing approach.
    Extracts only the main message, removes quoted content and headers.
    """
    if not body:
        return body
    
    # Skip forwarded messages completely
    FORWARDED_MESSAGE_TAG = "---------- Forwarded message"
    if FORWARDED_MESSAGE_TAG in body:
        return ""
    
    # Extract content by quote level
    def extract_by_quote_level(text):
        lines = text.split("\n")
        grouped_lines = {}
        for line in lines:
            quote_level = len(re.match(r"^>*", line).group())
            clean_line = re.sub(r"^>*\s*", "", line)
            if quote_level not in grouped_lines:
                grouped_lines[quote_level] = []
            grouped_lines[quote_level].append(clean_line)
        return grouped_lines
    
    email_with_thread = extract_by_quote_level(body)
    email_with_thread = ["\n".join(an_email).strip() for an_email in email_with_thread.values()]
    
    # Remove "On ... wrote:" style headers
    def remove_date_time_headers(email_body):
        pattern = re.compile(r"(^On.*wrote.*)|(^Am.*schrieb.*)", re.MULTILINE | re.DOTALL)
        match = pattern.search(email_body)
        if match:
            return (email_body[:match.start()] + email_body[match.end():]).strip()
        else:
            return email_body
    
    email_with_thread = [remove_date_time_headers(an_email) for an_email in email_with_thread]
    
    # Get the main email (quote level 0)
    main_email = email_with_thread.pop(0) if email_with_thread else ""
    
    return main_email.strip()


def remove_email_artifacts(body: str) -> str:
    """
    Remove common email artifacts like 'Sent from my iPhone',
    signatures, etc. without discarding the whole email.
    """
    if not body:
        return body
    
    # Remove "Sent from" patterns
    sent_from_patterns = [
        r'[Ss]ent from my \w+.*$',
        r'[Ss]ent from \w+ for \w+.*$', 
        r'[Ss]ent from [A-Za-z]+ [Mm]ail.*$',
        r'Get Outlook for \w+.*$',
        r'Sent via \w+.*$',
        r'Sent with \w+.*$',
    ]
    
    for pattern in sent_from_patterns:
        body = re.sub(pattern, '', body, flags=re.MULTILINE)
    
    # Remove common email signatures/footers
    footer_patterns = [
        r'\n--\s*\n.*$',  # Standard email signature delimiter
        r'\nBest regards,?\s*\n[A-Za-z\s]+$',
        r'\nThanks,?\s*\n[A-Za-z\s]+$',
    ]
    
    for pattern in footer_patterns:
        body = re.sub(pattern, '', body, flags=re.DOTALL)
    
    # Clean up extra whitespace
    body = body.strip()
    body = re.sub(r'\n{3,}', '\n\n', body)
    
    return body


def smart_clean_line_breaks(text: str) -> str:
    """
    Intelligently clean line breaks, preserving intentional formatting
    while removing email client word-wrapping artifacts
    """
    if not text:
        return text
        
    lines = text.split('\n')
    result = []
    i = 0
    
    while i < len(lines):
        current_line = lines[i].rstrip()
        
        # Skip empty lines (paragraph breaks)
        if not current_line:
            result.append('')
            i += 1
            continue
            
        # Check if this looks like a greeting/signature
        is_greeting = (
            (i < 3 or i >= len(lines) - 5) and
            len(current_line) < 60
        )
        
        # Check if line ends with sentence-ending punctuation
        ends_with_punctuation = current_line and current_line[-1] in '.!?:;'
        
        # Check if next line starts with capital
        next_starts_capital = (
            i + 1 < len(lines) and 
            lines[i + 1].strip() and 
            lines[i + 1].strip()[0].isupper()
        )
        
        # Check if current line is a list item
        is_list_item = bool(
            re.match(r'^\s*[-*•]\s+', current_line) or 
            re.match(r'^\s*\d+[.)]\s+', current_line)
        )
        
        # Check if line is very short
        is_very_short = len(current_line) < 40
        
        # Line ends with colon (often precedes a list)
        ends_with_colon = current_line and current_line[-1] == ':'
        
        should_preserve_break = (
            is_greeting or
            is_list_item or
            is_very_short or
            ends_with_colon or
            (i + 1 >= len(lines)) or
            (i + 1 < len(lines) and not lines[i + 1].strip()) or
            (ends_with_punctuation and next_starts_capital)
        )
        
        if should_preserve_break:
            result.append(current_line)
            i += 1
        else:
            # Merge with next line
            if i + 1 < len(lines) and lines[i + 1].strip():
                if current_line and not current_line.endswith('-'):
                    result.append(current_line + ' ' + lines[i + 1].strip())
                else:
                    # Remove hyphen and merge
                    result.append(current_line[:-1] + lines[i + 1].strip())
                i += 2
            else:
                result.append(current_line)
                i += 1
    
    # Clean up multiple consecutive empty lines
    cleaned = '\n'.join(result)
    cleaned = re.sub(r'\n{3,}', '\n\n', cleaned)
    
    return cleaned.strip()


@app.function(
    gpu="A10G",
    image=extraction_image,
    timeout=1800,
    volumes={"/cache": model_cache},
    memory=16384,
)
def extract_and_prepare_emails(
    user_id: str,
    gmail_token: Dict[str, Any],
    max_emails: int = 500
) -> Dict[str, Any]:
    """
    Extract emails from Gmail and prepare training data with smart cleaning
    and LLM-based prompt generation.
    """
    from google.oauth2.credentials import Credentials
    from googleapiclient.discovery import build
    import langdetect
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    
    print(f"Starting email extraction for user {user_id}")
    start_time = time.time()
    
    # Load Phi-3 model for prompt generation
    model_name = "microsoft/Phi-3-mini-4k-instruct"
    
    try:
        prompt_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16,
            device_map="auto",
            trust_remote_code=True,
            cache_dir="/cache"
        )
        
        prompt_tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            cache_dir="/cache"
        )
        prompt_tokenizer.pad_token = prompt_tokenizer.eos_token
        
    except Exception as e:
        print(f"Failed to load Phi-3 model: {e}")
        prompt_model = None
        prompt_tokenizer = None
    
    # Authenticate Gmail
    access_token = gmail_token.get('access_token')
    refresh_token = gmail_token.get('refresh_token')
    
    if access_token and not refresh_token:
        # Access token only authentication
        creds = Credentials(
            token=access_token,
            refresh_token="dummy_refresh_token",
            token_uri="https://oauth2.googleapis.com/token",
            client_id=gmail_token.get('client_id', 'dummy_client'),
            client_secret=gmail_token.get('client_secret', 'dummy_secret')
        )
        creds.expiry = None
    else:
        # Full OAuth flow
        creds = Credentials(
            token=access_token,
            refresh_token=refresh_token,
            token_uri="https://oauth2.googleapis.com/token",
            client_id=gmail_token.get('client_id'),
            client_secret=gmail_token.get('client_secret')
        )
    
    service = build('gmail', 'v1', credentials=creds)
    
    # Get sent messages
    try:
        results = service.users().messages().list(
            userId='me',
            labelIds=['SENT'],
            maxResults=max_emails
        ).execute()
        
        messages = results.get('messages', [])
        print(f"Found {len(messages)} sent messages")
        
    except Exception as e:
        print(f"Error fetching messages: {e}")
        return {"status": "failed", "error": str(e)}
    
    # Process emails
    clean_emails = []
    training_data = []
    discarded = {
        "too_short": 0, "non_english": 0, "forwarded": 0, "empty": 0,
        "too_long": 0, "code_files": 0, "reply_or_forward": 0
    }
    
    for i, msg_info in enumerate(messages):
        try:
            # Get full message
            msg = service.users().messages().get(
                userId='me',
                id=msg_info['id']
            ).execute()
            
            # Extract email body
            body = ""
            subject = ""
            
            # Get headers
            headers = msg['payload'].get('headers', [])
            for header in headers:
                if header['name'] == 'Subject':
                    subject = header['value']
            
            # Skip replies and forwards
            if subject and (subject.startswith("Re:") or subject.startswith("Fwd:") or 
                           subject.startswith("RE:") or subject.startswith("FWD:")):
                discarded["reply_or_forward"] += 1
                continue
            
            # Extract body from parts
            def extract_body(payload):
                body = ""
                if 'parts' in payload:
                    for part in payload['parts']:
                        if part['mimeType'] == 'text/plain':
                            data = part['body'].get('data', '')
                            if data:
                                import base64
                                body += base64.urlsafe_b64decode(data).decode('utf-8', errors='ignore')
                        elif 'parts' in part:
                            body += extract_body(part)
                elif payload['body'].get('data'):
                    import base64
                    body = base64.urlsafe_b64decode(payload['body']['data']).decode('utf-8', errors='ignore')
                return body
            
            body = extract_body(msg['payload'])
            
            # Apply cleaning
            body = clean_email_content(body)
            body = remove_email_artifacts(body)
            body = smart_clean_line_breaks(body)
            
            # Skip if empty or too short
            if not body or len(body.split()) < 10:
                discarded["too_short"] += 1
                continue
            
            # Skip if too long
            if len(body) > 800:
                discarded["too_long"] += 1
                continue
            
            # Check language (English only)
            try:
                if body and langdetect.detect(body) != 'en':
                    discarded["non_english"] += 1
                    continue
            except:
                discarded["non_english"] += 1
                continue
            
            # Skip code/technical content
            code_indicators = [
                'import ', 'from ', 'class ', 'def ', 'function',
                'torch.', 'console.log', '{', '}', 'return '
            ]
            if any(indicator in body for indicator in code_indicators):
                discarded["code_files"] += 1
                continue
            
            # Create training sample
            if body and subject:
                clean_emails.append({
                    "email": body,
                    "subject": subject
                })
                
                # Generate instruction using LLM or template
                if prompt_model and prompt_tokenizer:
                    try:
                        instruction = generate_prompt_for_email(body, subject, prompt_model, prompt_tokenizer)
                    except:
                        instruction = f"Write an email with subject: {subject}"
                else:
                    instruction = f"Write an email with subject: {subject}"
                
                training_data.append({
                    "instruction": "You are an AI assistant that writes emails in the user's personal style. Generate ONLY the email content based on the request.",
                    "input": instruction,
                    "output": body
                })
                
        except Exception as e:
            print(f"Error processing message: {e}")
            continue
    
    processing_time = time.time() - start_time
    
    # Save results to cache
    output_dir = f"/cache/users/{user_id}"
    os.makedirs(output_dir, exist_ok=True)
    
    # Save training data
    with open(f"{output_dir}/training_data.json", 'w') as f:
        json.dump(training_data, f, indent=2)
    
    print(f"Extraction complete: {len(clean_emails)} emails processed")
    print(f"Discarded: {discarded}")
    
    # Clean up model from GPU memory
    if prompt_model is not None:
        del prompt_model
        del prompt_tokenizer
        torch.cuda.empty_cache()
    
    return {
        "status": "success",
        "user_id": user_id,
        "emails_extracted": len(clean_emails),
        "training_samples": len(training_data),
        "discarded": discarded,
        "processing_time": processing_time
    }


@app.function(
    gpu="A10G",
    image=training_image,
    timeout=1800,
    volumes={"/cache": model_cache},
)
def train_personalized_model(
    user_id: str,
    email_data: Optional[List[Dict[str, str]]] = None,
    model_name: str = "meta-llama/Llama-3.2-3B-Instruct",  # Smaller model by default
    load_from_extraction: bool = True
) -> Dict[str, Any]:
    """
    Train a personalized model for a user based on their email data.
    """
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        TrainingArguments,
        Trainer,
        DataCollatorForLanguageModeling,
        BitsAndBytesConfig
    )
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from datasets import Dataset
    
    # Load training data from extraction if requested
    if load_from_extraction and not email_data:
        training_data_path = f"/cache/users/{user_id}/training_data.json"
        if os.path.exists(training_data_path):
            with open(training_data_path, 'r') as f:
                email_data = json.load(f)
        else:
            raise ValueError(f"No training data found at {training_data_path}")
    
    if not email_data:
        raise ValueError("email_data cannot be empty")
    
    print(f"Starting training for user {user_id} with {len(email_data)} samples")
    start_time = time.time()
    
    # Load tokenizer and model
    tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="/cache")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Clear CUDA cache before loading model
    torch.cuda.empty_cache()
    
    # Load model with 4-bit quantization
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto",
        cache_dir="/cache",
        torch_dtype=torch.float16
    )
    
    # Prepare for training
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    
    # Configure LoRA
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules="all-linear",
        lora_dropout=0.1,
        bias="none",
        task_type="CAUSAL_LM"
    )
    
    model = get_peft_model(model, lora_config)
    model.train()
    
    # Prepare training data
    def format_instruction(sample):
        instruction = sample.get('instruction', '')
        user_input = sample.get('input', '')
        output = sample.get('output', '')
        
        if instruction and user_input:
            full_prompt = f"{instruction}\n\nRequest: {user_input}"
        elif user_input:
            full_prompt = user_input
        else:
            full_prompt = instruction
        
        # Format for the model
        return f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{full_prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n{output}<|eot_id|>"
    
    texts = [format_instruction(email) for email in email_data]
    
    # Tokenize data
    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=512
        )
    
    dataset = Dataset.from_dict({"text": texts})
    tokenized_dataset = dataset.map(tokenize_function, batched=True)
    tokenized_dataset = tokenized_dataset.remove_columns(["text"])
    
    # Training arguments
    training_args = TrainingArguments(
        output_dir=f"/tmp/model_{user_id}",
        num_train_epochs=5,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=8,
        warmup_steps=10,
        logging_steps=10,
        save_strategy="epoch",
        eval_strategy="no",
        learning_rate=2e-4,
        fp16=True,
        optim="adamw_8bit",
        gradient_checkpointing=True,
        max_grad_norm=1.0,
    )
    
    # Create data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
        pad_to_multiple_of=8
    )
    
    # Create trainer and train
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )
    
    trainer.train()
    
    # Save model
    output_path = f"/cache/models/{user_id}"
    os.makedirs(output_path, exist_ok=True)
    trainer.save_model(output_path)
    tokenizer.save_pretrained(output_path)
    
    torch.cuda.empty_cache()
    
    training_time = time.time() - start_time
    
    return {
        "status": "completed",
        "model_path": f"cache://{output_path}",
        "training_time": training_time
    }


@app.cls(
    gpu="A10G",
    image=training_image,
    timeout=300,
    volumes={"/cache": model_cache},
    container_idle_timeout=3600,
    memory=32768,
)
class InferenceService:
    def __init__(self):
        """Pre-load the base model once when container starts"""
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        # Base model
        self.base_model_name = "meta-llama/Llama-3.2-3B-Instruct"
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.base_model_name,
            cache_dir="/cache"
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load base model
        self.base_model = AutoModelForCausalLM.from_pretrained(
            self.base_model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            cache_dir="/cache"
        )
        
        # Cache for loaded adapters
        self.adapter_cache = {}
    
    @modal.method()
    def generate(self, user_id: str, prompt: str, max_tokens: int = 150) -> Dict:
        """Generate text using user's personalized model"""
        from peft import PeftModel
        import torch
        from transformers import pipeline
        
        start_time = time.time()
        
        # Check if adapter is cached
        if user_id in self.adapter_cache:
            model = self.adapter_cache[user_id]
        else:
            # Load user's adapter
            adapter_path = f"/cache/models/{user_id}"
            if os.path.exists(adapter_path):
                model = PeftModel.from_pretrained(
                    self.base_model,
                    adapter_path,
                    torch_dtype=torch.float16
                )
                self.adapter_cache[user_id] = model
            else:
                # Fallback to base model
                model = self.base_model
        
        # Create pipeline
        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=self.tokenizer,
            device_map="auto"
        )
        
        # Format prompt
        system_instruction = "You are an AI assistant that writes emails in the user's personal style."
        formatted_prompt = f"<|begin_of_text|><|start_header_id|>user<|end_header_id|>\n\n{system_instruction}\n\nRequest: {prompt}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        
        # Generate
        result = pipe(
            formatted_prompt,
            max_new_tokens=max_tokens,
            temperature=0.7,
            do_sample=True,
            top_p=0.9,
            pad_token_id=self.tokenizer.eos_token_id
        )
        
        generated_text = result[0]["generated_text"]
        
        # Extract assistant's response
        if "<|start_header_id|>assistant<|end_header_id|>" in generated_text:
            parts = generated_text.split("<|start_header_id|>assistant<|end_header_id|>")
            if len(parts) > 1:
                generated_text = parts[-1].split("<|eot_id|>")[0].rstrip()
        elif generated_text.startswith(formatted_prompt):
            generated_text = generated_text[len(formatted_prompt):].rstrip()
        
        total_time = time.time() - start_time
        
        return {
            "generated_text": generated_text,
            "user_id": user_id,
            "generation_time": f"{total_time:.2f}s"
        }


# Legacy function for backwards compatibility
@app.function(
    gpu="A10G",
    image=training_image,
    timeout=300,
    volumes={"/cache": model_cache},
    memory=32768,
)
def run_inference(user_id: str, prompt: str, max_tokens: int = 100) -> Dict[str, str]:
    """Legacy inference function"""
    inference = InferenceService()
    result = inference.generate(user_id, prompt, max_tokens)
    return {"generated_text": result.get("generated_text", "")}