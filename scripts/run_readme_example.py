from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd 
import torch
import torch.nn.functional as F
import typer
from PIL import Image

app = typer.Typer(add_completion=False)


DEFAULT_TEXTS: list[str] = [
    "A British Shorthair cat with plush, bluish-gray fur is lounging on a deep green velvet sofa. "
    "The cat is partially tucked under a multi-colored woven jumper.",
    "A British Shorthair cat with plush, bluish-gray fur is lounging on a deep green velvet sofa. "
    "The cat is partially tucked under a multi-colored woven blanket.",
    "A British Shorthair cat with plush, bluish-gray fur is lounging on a deep green velvet sofa. "
    "The cat is partially tucked under a multi-colored woven blanket with fringed edges.",
    "A British Shorthair cat with dense, bluish-gray fur and striking amber eyes is lying on a rich, dark green velvet sofa with deep vertical channel tufting. "
    "The cat is nestled cozily beneath a thick, handwoven blanket that features a wavy zigzag pattern in soft pastel tones of pink, beige, and golden yellow. "
    "The fringed edges of the blanket spill gently over the edge of the cushion, partially concealing the cat’s plump body while its head and one paw peek out. "
    "The texture of the velvet contrasts with the softness of the cat’s fur and the intricate weave of the blanket, creating a harmonious blend of comfort, color, and form in the tranquil setting."
]

def _load_texts_from_file(file_path: Path) -> list[str]:
    with open(file_path, "r") as f:
        return "".join(f.readlines())

def _load_texts_from_stream(stream: object) -> list[str]:
    raw = getattr(stream, "read")()
    raw = raw.strip()
    if not raw:
        return []

    # If the input looks like JSON, allow a JSON list of strings:
    #   ["caption 1", "caption 2", ...]
    if raw.startswith("["):
        parsed = json.loads(raw)
        if not isinstance(parsed, list) or not all(isinstance(x, str) for x in parsed):
            raise typer.BadParameter("stdin/file JSON must be a JSON list of strings")
        return [x.strip() for x in parsed if x.strip()]

    # Otherwise treat as "one caption per line".
    return [line.strip() for line in raw.splitlines() if line.strip()]


def _resolve_file(path: Path, *, repo_root: Path) -> Path:
    if path.is_file():
        return path

    candidate = (repo_root / path).resolve()
    if candidate.is_file():
        return candidate

    # README sometimes prefixes paths with "SPECS/" even when you are already in the SPECS repo.
    if path.parts and path.parts[0] == "SPECS":
        candidate = (repo_root / Path(*path.parts[1:])).resolve()
        if candidate.is_file():
            return candidate

    raise typer.BadParameter(f"File not found: {path} (also tried relative to {repo_root})")


@app.command()
def main(
    model_path: Path = typer.Option(
        Path("spec.pt"),
        help="Path to the SPECS checkpoint (used when --backend=specs).",
    ),
    longclip_openai_ckpt: Path = typer.Option(
        Path("openai_b32_longclip.pt"),
        help="Path to the LongCLIP OpenAI ViT-B/32 checkpoint (used when --backend=longclip_openai).",
    ),
    image_path: Path = typer.Option(
        Path("SPECS/images/cat.png"),
        help="Path to an image (README uses SPECS/images/cat.png).",
    ),
    texts_file: Path | None = typer.Option(
        None,
        help="Load captions from a file. Use '-' to read from stdin. Format: one caption per line, or a JSON list of strings.",
    ),
    texts_stdin: bool = typer.Option(
        False,
        help="Read captions from stdin. Format: one caption per line, or a JSON list of strings.",
    ),
    backend: str = typer.Option(
        "specs",
        help="Which model to use: specs|longclip_openai|clip",
    ),
    clip_model: str = typer.Option(
        "ViT-B/32",
        help="OpenAI CLIP model name (used when --backend=clip). Example: ViT-B/32",
    ),
    clip_truncate: bool = typer.Option(
        True,
        help="When --backend=clip, truncate captions that exceed CLIP's 77-token limit (prevents 'Input is too long' errors).",
    ),
    output: str = typer.Option(
        "text",
        help="Output format: text|json",
    ),
    print_mean: bool = typer.Option(
        False,
        help="When --output=text, also print the mean score as `Mean: <value>` (easy to parse).",
    ),
    device: str = typer.Option(
        "auto",
        help="auto|cpu|cuda",
    ),
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))

    # Import after sys.path tweak so `from model import longclip` works when executed anywhere.
    from model import longclip  # noqa: PLC0415

    resolved_image_path = _resolve_file(image_path, repo_root=repo_root)

    if backend not in {"specs", "longclip_openai", "clip"}:
        raise typer.BadParameter("backend must be one of: specs, longclip_openai, clip")

    resolved_model_path: Path | None = None
    resolved_longclip_openai_ckpt: Path | None = None
    if backend == "specs":
        resolved_model_path = _resolve_file(model_path, repo_root=repo_root)
    elif backend == "longclip_openai":
        resolved_longclip_openai_ckpt = _resolve_file(longclip_openai_ckpt, repo_root=repo_root)

    if texts_file is not None and texts_stdin:
        raise typer.BadParameter("Use only one of: --texts-file or --texts-stdin")

    if texts_stdin:
        texts = _load_texts_from_stream(sys.stdin)

    elif texts_file is not None:
        texts = pd.read_csv(texts_file, header=None)
        texts = str(texts.iloc[0].tolist())

    else:
        texts = DEFAULT_TEXTS
    
    
    if not texts:
        raise typer.BadParameter("No captions found. Provide at least 1 caption via stdin/file, or omit to use defaults.")
    
    if device == "auto":
        resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device in {"cpu", "cuda"}:
        resolved_device = device
    else:
        raise typer.BadParameter("device must be one of: auto, cpu, cuda")

    if output not in {"text", "json"}:
        raise typer.BadParameter("output must be one of: text, json")

    if output == "text":
        print(f"Using device: {resolved_device}")

    if backend in {"specs", "longclip_openai"}:
        ckpt_path = resolved_model_path if backend == "specs" else resolved_longclip_openai_ckpt
        model, preprocess = longclip.load(str(ckpt_path), device=resolved_device)  # pyright: ignore[reportArgumentType]
        model.eval()

        def _encode_image(image_tensor: torch.Tensor) -> torch.Tensor:
            return model.encode_image(image_tensor)

        def _encode_text(text_tokens_: torch.Tensor) -> torch.Tensor:
            return model.encode_text(text_tokens_)

        tokenize = longclip.tokenize
    else:
        import clip  # noqa: PLC0415

        model, preprocess = clip.load(clip_model, device=resolved_device)
        model.eval()

        def _encode_image(image_tensor: torch.Tensor) -> torch.Tensor:
            return model.encode_image(image_tensor)

        def _encode_text(text_tokens_: torch.Tensor) -> torch.Tensor:
            return model.encode_text(text_tokens_)

        def tokenize(texts_: list[str]) -> torch.Tensor:
            # clip.tokenize will truncate the captions that exceed CLIP's 77-token limit
            # if clip_truncate is True
            return clip.tokenize(texts_, truncate=clip_truncate)

    image = preprocess(Image.open(resolved_image_path)).unsqueeze(0).to(resolved_device)
    text_tokens = tokenize(texts).to(resolved_device)

    with torch.no_grad():
        image_features = _encode_image(image)
        text_features = _encode_text(text_tokens)

        similarity = F.cosine_similarity(
            image_features.unsqueeze(1),
            text_features.unsqueeze(0),
            dim=-1,
        )
        specs_scores = torch.clamp((similarity + 1.0) / 2.0, min=0.0)

    if backend == "clip":
        label = f"clip:{clip_model}"
    elif backend == "specs":
        label = f"specs:{resolved_model_path.name if resolved_model_path else 'spec.pt'}"
    else:
        label = f"longclip_openai:{resolved_longclip_openai_ckpt.name if resolved_longclip_openai_ckpt else 'openai_b32_longclip.pt'}"

    mean_score = float(specs_scores.mean().item())
    scores = specs_scores.item()

    if output == "json":
        print(
            json.dumps(
                {
                    "backend": backend,
                    "label": label,
                    "device": resolved_device,
                    "scores": scores,
                    "mean": mean_score,
                },
                ensure_ascii=False,
            )
        )
        return

    #for i, score in enumerate(scores):
    #    print(f" Text {i + 1}: {score:.4f}")
    #if print_mean:
    #    print(f"Mean: {mean_score:.6f}")
    
    return

if __name__ == "__main__":
    app()


