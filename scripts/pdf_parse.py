import os
import re
from pathlib import Path
from typing import Any, Dict, Optional

from llama_cloud import AsyncLlamaCloud


DEFAULT_PARSE_TIER = "agentic"
DEFAULT_PARSE_VERSION = "latest"
DEFAULT_INPUT_OPTIONS: Dict[str, Any] = {}
DEFAULT_OUTPUT_OPTIONS: Dict[str, Any] = {
	"markdown": {
		"tables": {
			"output_tables_as_markdown": False,
		},
	},
	"images_to_save": ["screenshot"],
}
DEFAULT_PROCESSING_OPTIONS: Dict[str, Any] = {
	"ignore": {
		"ignore_diagonal_text": True,
	},
	"ocr_parameters": {
		"languages": ["fr"],
	},
}
DEFAULT_EXPAND = ["text", "markdown", "items", "images_content_metadata"]


def get_llama_api_key(env_var: str = "LLAMA_API_KEY") -> str:
	api_key = os.environ.get(env_var)
	if not api_key:
		raise ValueError(f"Missing API key in environment variable: {env_var}")
	return api_key


def create_llama_client(api_key: Optional[str] = None, env_var: str = "LLAMA_API_KEY") -> AsyncLlamaCloud:
	resolved_api_key = api_key or get_llama_api_key(env_var=env_var)
	return AsyncLlamaCloud(api_key=resolved_api_key)


async def upload_file_for_parse(
	client: AsyncLlamaCloud,
	file_path: str,
	purpose: str = "parse",
) -> Any:
	if not Path(file_path).exists():
		raise FileNotFoundError(f"File not found: {file_path}")
	return await client.files.create(file=file_path, purpose=purpose)


async def parse_uploaded_file(
	client: AsyncLlamaCloud,
	file_id: str,
	tier: str = DEFAULT_PARSE_TIER,
	version: str = DEFAULT_PARSE_VERSION,
	input_options: Optional[Dict[str, Any]] = None,
	output_options: Optional[Dict[str, Any]] = None,
	processing_options: Optional[Dict[str, Any]] = None,
	expand: Optional[list[str]] = None,
) -> Any:
	return await client.parsing.parse(
		file_id=file_id,
		tier=tier,
		version=version,
		input_options=input_options if input_options is not None else DEFAULT_INPUT_OPTIONS,
		output_options=output_options if output_options is not None else DEFAULT_OUTPUT_OPTIONS,
		processing_options=processing_options if processing_options is not None else DEFAULT_PROCESSING_OPTIONS,
		expand=expand if expand is not None else DEFAULT_EXPAND,
	)


async def parse_pdf_file(
	file_path: str,
	api_key: Optional[str] = None,
	env_var: str = "LLAMA_API_KEY",
	purpose: str = "parse",
	tier: str = DEFAULT_PARSE_TIER,
	version: str = DEFAULT_PARSE_VERSION,
	input_options: Optional[Dict[str, Any]] = None,
	output_options: Optional[Dict[str, Any]] = None,
	processing_options: Optional[Dict[str, Any]] = None,
	expand: Optional[list[str]] = None,
) -> Any:
	client = create_llama_client(api_key=api_key, env_var=env_var)
	file_obj = await upload_file_for_parse(client=client, file_path=file_path, purpose=purpose)
	return await parse_uploaded_file(
		client=client,
		file_id=file_obj.id,
		tier=tier,
		version=version,
		input_options=input_options,
		output_options=output_options,
		processing_options=processing_options,
		expand=expand,
	)


def extract_metadata_from_filename(filename: str) -> Dict[str, str]:
	base_name = os.path.basename(filename).replace(".pdf", "")
	parts = base_name.split("-")

	if len(parts) >= 4:
		return {
			"bank": parts[1],
			"month": parts[2],
			"year": parts[3],
		}
	return {"filename": base_name}


def clean_financial_value(value: Any) -> Any:
	if not isinstance(value, str):
		return value

	stripped = value.strip()

	if re.match(r"^\([\d\.,]+\)$", stripped):
		stripped = "-" + stripped[1:-1].strip()

	if re.match(r"^-?[\d\.,]+$", stripped):
		stripped = stripped.replace(".", ",")

	return stripped
