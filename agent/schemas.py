"""Schemas Pydantic, enums fechados e registros de estado do agente CDC (R1 / R4)."""
from __future__ import annotations

import re
import unicodedata
from datetime import date, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

MAX_BUSCAR_TOP_K = 8
MAX_ARTIGOS_CITADOS = 3
_ARTICLE_KEY_RE = re.compile(r"^(?:art(?:igo)?\.?\s*)?(\d{1,3}(?:-[A-Za-z])?)$", re.I)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_BR_DATE_RE = re.compile(r"^(\d{2})/(\d{2})/(\d{4})$")


def _strip_accents(value: str) -> str:
    norm = unicodedata.normalize("NFKD", value)
    return "".join(ch for ch in norm if not unicodedata.combining(ch))


def _normalize_enum_token(value: Any) -> Any:
    if not isinstance(value, str):
        return value
    cleaned = _strip_accents(value.strip().lower())
    cleaned = re.sub(r"[\s\-]+", "_", cleaned)
    return cleaned


def _parse_real_date(value: Any) -> Any:
    """Aceita datetime.date, 'AAAA-MM-DD' ou 'DD/MM/AAAA', rejeitando datas inexistentes."""
    if value is None or isinstance(value, date) and not isinstance(value, datetime):
        return value
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, str):
        raw = value.strip()
        if not raw:
            return None
        if _ISO_DATE_RE.match(raw):
            return date.fromisoformat(raw)
        br_match = _BR_DATE_RE.match(raw)
        if br_match:
            day, month, year = map(int, br_match.groups())
            return date(year, month, day)
        raise ValueError(
            f"Data inválida: {value!r}. Use o formato ISO AAAA-MM-DD (ex.: 2026-12-01) ou DD/MM/AAAA."
        )
    raise ValueError(f"Tipo inválido para data: {type(value).__name__}.")


class TipoBem(str, Enum):
    PRODUTO = "produto"
    SERVICO = "servico"


class CanalCompra(str, Enum):
    LOJA_FISICA = "loja_fisica"
    INTERNET = "internet"
    TELEFONE = "telefone"
    DOMICILIO = "domicilio"


class ClassificacaoCaso(str, Enum):
    FATO_DO_PRODUTO = "fato_do_produto"
    VICIO = "vicio"
    ARREPENDIMENTO = "arrependimento"
    COBRANCA_INDEVIDA = "cobranca_indevida"
    NEGATIVACAO = "negativacao"
    OUTRO = "outro"


class RegraPrazo(str, Enum):
    ART_49_ARREPENDIMENTO = "art_49_arrependimento"
    ART_26_I_VICIO_NAO_DURAVEL = "art_26_i_vicio_nao_duravel"
    ART_26_II_VICIO_DURAVEL = "art_26_ii_vicio_duravel"
    ART_18_P1_SANAR_VICIO = "art_18_p1_sanar_vicio"
    ART_27_FATO_PRODUTO = "art_27_fato_produto"
    ART_43_P1_CADASTRO_NEGATIVO = "art_43_p1_cadastro_negativo"


class BuscarCdcInput(BaseModel):
    """Parâmetros validados para consulta ao índice do CDC."""

    model_config = ConfigDict(extra="forbid")

    consulta: str = Field(
        ...,
        min_length=2,
        max_length=500,
        description="Consulta em português para buscar dispositivos no Código de Defesa do Consumidor.",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=MAX_BUSCAR_TOP_K,
        description=f"Quantidade máxima de trechos recuperados (1 a {MAX_BUSCAR_TOP_K}).",
    )
    artigos_citados: list[str] | None = Field(
        default=None,
        max_length=MAX_ARTIGOS_CITADOS,
        description="Lista opcional de números de artigos para lookup direto (ex.: ['18', '26', '49']).",
    )

    @field_validator("consulta")
    @classmethod
    def _validate_consulta(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < 2:
            raise ValueError("A consulta deve conter pelo menos 2 caracteres úteis.")
        return cleaned

    @field_validator("artigos_citados")
    @classmethod
    def _validate_artigos(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        normalized: list[str] = []
        for raw in value:
            match = _ARTICLE_KEY_RE.match(str(raw).strip())
            if not match:
                raise ValueError(
                    f"Referência de artigo inválida: {raw!r}. Use números como '18', '26' ou '54-A'."
                )
            key = match.group(1).upper()
            if key not in normalized:
                normalized.append(key)
        return normalized or None


class FatosCaso(BaseModel):
    """Ficha estruturada com os fatos informados pelo consumidor (nunca supõe datas)."""

    model_config = ConfigDict(extra="forbid")

    tipo_bem: TipoBem | None = Field(
        default=None,
        description="Se o caso envolve 'produto' ou 'servico'. Deixe null se não informado.",
    )
    duravel: bool | None = Field(
        default=None,
        description="True para bem durável (ex.: celular, eletrodoméstico), False para não durável (ex.: alimento). Null se incerto.",
    )
    canal_compra: CanalCompra | None = Field(
        default=None,
        description="Canal da contratação: 'loja_fisica', 'internet', 'telefone' ou 'domicilio'. Null se não informado.",
    )
    data_compra: date | None = Field(
        default=None,
        description="Data da compra ou assinatura do contrato (AAAA-MM-DD). Nunca invente ou estime.",
    )
    data_recebimento: date | None = Field(
        default=None,
        description="Data de entrega efetiva do produto ou término do serviço (AAAA-MM-DD). Nunca suponha igual à data da compra.",
    )
    data_ciencia_defeito: date | None = Field(
        default=None,
        description="Data em que o defeito oculto, dano ou registro negativo ficou evidenciado (AAAA-MM-DD).",
    )
    valor: float | None = Field(
        default=None,
        ge=0.0,
        description="Valor envolvido em reais, se informado pelo usuário.",
    )
    descricao_problema: str | None = Field(
        default=None,
        max_length=2000,
        description="Resumo objetivo do problema relatado pelo consumidor.",
    )
    houve_dano_saude_seguranca: bool | None = Field(
        default=None,
        description="True se houve acidente de consumo ou risco/dano à saúde, integridade ou segurança; False se foi apenas defeito funcional/qualidade.",
    )
    contato_previo_fornecedor: bool | None = Field(
        default=None,
        description="True se o consumidor já procurou/reclamou com o fornecedor; False se ainda não procurou; null se não informado.",
    )
    data_contato_previo: date | None = Field(
        default=None,
        description="Data da reclamação ou entrega do produto ao fornecedor para conserto (AAAA-MM-DD).",
    )
    resposta_do_fornecedor: str | None = Field(
        default=None,
        max_length=1000,
        description="Resposta dada pelo fornecedor, se já houve contato prévio.",
    )

    @field_validator("tipo_bem", mode="before")
    @classmethod
    def _norm_tipo_bem(cls, value: Any) -> Any:
        return _normalize_enum_token(value)

    @field_validator("canal_compra", mode="before")
    @classmethod
    def _norm_canal_compra(cls, value: Any) -> Any:
        return _normalize_enum_token(value)

    @field_validator("data_compra", "data_recebimento", "data_ciencia_defeito", "data_contato_previo", mode="before")
    @classmethod
    def _norm_dates(cls, value: Any) -> Any:
        return _parse_real_date(value)

    @field_validator("descricao_problema", "resposta_do_fornecedor")
    @classmethod
    def _clean_text(cls, value: str | None) -> str | None:
        if value is None:
            return None
        cleaned = " ".join(value.split())
        return cleaned or None

    def merge_with(self, incoming: FatosCaso) -> FatosCaso:
        """Mescla os campos não nulos de `incoming` sobre a ficha atual."""
        merged = self.model_dump()
        for field_name, field_value in incoming.model_dump().items():
            if field_value is not None:
                merged[field_name] = field_value
        return FatosCaso(**merged)

    def to_json_dict(self) -> dict[str, Any]:
        """Serializa a ficha para dict compatível com JSON (datas em ISO)."""
        return self.model_dump(mode="json")

    def non_null_fields(self) -> dict[str, Any]:
        """Retorna apenas os campos preenchidos em formato compatível com JSON."""
        return {k: v for k, v in self.to_json_dict().items() if v is not None}


class PrazoInput(BaseModel):
    """Entradas validadas para cálculo determinístico de prazos do CDC."""

    model_config = ConfigDict(extra="forbid")

    regra: RegraPrazo = Field(
        ...,
        description=(
            "Regra legal a calcular: 'art_49_arrependimento' (7 dias), "
            "'art_26_i_vicio_nao_duravel' (30 dias), 'art_26_ii_vicio_duravel' (90 dias), "
            "'art_18_p1_sanar_vicio' (30 dias), 'art_27_fato_produto' (5 anos) ou "
            "'art_43_p1_cadastro_negativo' (5 anos)."
        ),
    )
    data_compra: date | None = Field(default=None, description="Data da compra ou assinatura (AAAA-MM-DD).")
    data_recebimento: date | None = Field(default=None, description="Data da entrega efetiva ou término do serviço (AAAA-MM-DD).")
    data_ciencia_defeito: date | None = Field(default=None, description="Data da constatação de vício oculto, dano ou negativação (AAAA-MM-DD).")
    data_contato_previo: date | None = Field(default=None, description="Data da reclamação formal ao fornecedor (AAAA-MM-DD).")
    data_referencia: date = Field(
        default_factory=date.today,
        description="Data de referência ('hoje') para comparar o vencimento (AAAA-MM-DD).",
    )
    vicio_oculto: bool = Field(
        default=False,
        description="Para Art. 26: True quando o vício é oculto (conta de data_ciencia_defeito, § 3º); False para vício aparente (conta de data_recebimento, § 1º).",
    )
    reclamacao_pendente_sem_resposta: bool = Field(
        default=False,
        description="Para Art. 26 § 2º, I: True se já existe reclamação comprovada ao fornecedor aguardando resposta negativa inequívoca.",
    )

    @field_validator("regra", mode="before")
    @classmethod
    def _norm_regra(cls, value: Any) -> Any:
        return _normalize_enum_token(value)

    @field_validator(
        "data_compra",
        "data_recebimento",
        "data_ciencia_defeito",
        "data_contato_previo",
        "data_referencia",
        mode="before",
    )
    @classmethod
    def _norm_dates(cls, value: Any) -> Any:
        return _parse_real_date(value)

    @model_validator(mode="after")
    def _validate_chronology(self) -> PrazoInput:
        date_fields = (
            ("data_compra", self.data_compra),
            ("data_recebimento", self.data_recebimento),
            ("data_ciencia_defeito", self.data_ciencia_defeito),
            ("data_contato_previo", self.data_contato_previo),
        )
        for field_name, field_date in date_fields:
            if field_date is not None and field_date > self.data_referencia:
                raise ValueError(
                    f"Data futura inválida em {field_name} ({field_date.isoformat()}): "
                    f"é posterior à data de referência ({self.data_referencia.isoformat()})."
                )
            if field_date is not None and field_date.year < 1990:
                raise ValueError(
                    f"Data inválida em {field_name} ({field_date.isoformat()}): "
                    "anterior à promulgação do CDC (1990)."
                )
        if (
            self.data_compra is not None
            and self.data_recebimento is not None
            and self.data_recebimento < self.data_compra
        ):
            raise ValueError(
                f"data_recebimento ({self.data_recebimento.isoformat()}) não pode ser anterior "
                f"a data_compra ({self.data_compra.isoformat()})."
            )
        return self


class ReclamacaoInput(BaseModel):
    """Entradas validadas para geração do rascunho de reclamação em Markdown."""

    model_config = ConfigDict(extra="forbid")

    nome_arquivo: str = Field(
        ...,
        min_length=1,
        max_length=100,
        description="Nome do arquivo Markdown (sem barras ou caminhos), ex.: 'reclamacao_celular.md'.",
    )
    fornecedor: str = Field(
        ...,
        min_length=2,
        max_length=150,
        description="Nome da loja, fabricante ou prestador (use apenas dados fictícios).",
    )
    consumidor_nome: str = Field(
        default="Consumidor(a) (dados fictícios)",
        min_length=2,
        max_length=150,
        description="Nome do consumidor (use apenas dados fictícios).",
    )
    resumo_fatos: str = Field(
        ...,
        min_length=10,
        max_length=3000,
        description="Relato objetivo dos fatos do caso.",
    )
    classificacao: ClassificacaoCaso = Field(
        ...,
        description="Classificação jurídica sugerida para o caso.",
    )
    artigos_fundamento: list[str] = Field(
        ...,
        min_length=1,
        max_length=10,
        description="Lista de artigos do CDC que fundamentam a reclamação (ex.: ['Art. 18, § 1º', 'Art. 26, II']).",
    )
    pedido_consumidor: str = Field(
        ...,
        min_length=5,
        max_length=1500,
        description="Providência solicitada pelo consumidor ao fornecedor.",
    )
    prazo_informado: str | None = Field(
        default=None,
        max_length=500,
        description="Resumo do prazo calculado, quando aplicável.",
    )
    valor_envolvido: float | None = Field(default=None, ge=0.0)
    data_compra: date | None = Field(default=None)
    data_recebimento: date | None = Field(default=None)
    data_contato_previo: date | None = Field(default=None)

    @field_validator("classificacao", mode="before")
    @classmethod
    def _norm_classificacao(cls, value: Any) -> Any:
        return _normalize_enum_token(value)

    @field_validator("data_compra", "data_recebimento", "data_contato_previo", mode="before")
    @classmethod
    def _norm_dates(cls, value: Any) -> Any:
        return _parse_real_date(value)

    @field_validator("nome_arquivo")
    @classmethod
    def _reject_path_traversal(cls, value: str) -> str:
        raw = value.strip()
        if not raw:
            raise ValueError("nome_arquivo não pode ser vazio.")
        if "\x00" in raw or "/" in raw or "\\" in raw or ".." in raw or ":" in raw:
            raise ValueError(
                "nome_arquivo inválido: informe apenas o nome do arquivo, sem diretórios ou '..'."
            )
        return raw

    @field_validator("artigos_fundamento")
    @classmethod
    def _clean_artigos(cls, value: list[str]) -> list[str]:
        cleaned = [" ".join(str(item).split()) for item in value if str(item).strip()]
        if not cleaned:
            raise ValueError("Informe ao menos um artigo de fundamento.")
        return cleaned


class SourceRegistry:
    """Registro acumulativo de fontes recuperadas por execução com IDs S# estáveis.

    Mantém a ordem de inserção para compatibilidade direta com `llm.finalize_answer(answer, registry.hits)`.
    """

    def __init__(self) -> None:
        self._hits: list[dict[str, Any]] = []
        self._key_to_source_id: dict[str, str] = {}

    @staticmethod
    def _hit_key(hit: dict[str, Any]) -> str:
        if hit.get("id"):
            return f"id:{hit['id']}"
        meta = hit.get("metadata", {}) or {}
        locator = meta.get("locator") or meta.get("article") or ""
        page = meta.get("page_start", "")
        text_head = str(hit.get("text", ""))[:120]
        return f"fallback:{locator}|{page}|{text_head}"

    def register(self, hits: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any]]]:
        """Registra hits e devolve pares (source_id, hit) preservando IDs já atribuídos."""
        resolved: list[tuple[str, dict[str, Any]]] = []
        for hit in hits:
            key = self._hit_key(hit)
            source_id = self._key_to_source_id.get(key)
            if source_id is None:
                source_id = f"S{len(self._hits) + 1}"
                self._key_to_source_id[key] = source_id
                self._hits.append(dict(hit))
            resolved.append((source_id, hit))
        return resolved

    @property
    def hits(self) -> list[dict[str, Any]]:
        """Lista ordenada de hits compatível com `llm.finalize_answer`."""
        return list(self._hits)

    def clear(self) -> None:
        self._hits.clear()
        self._key_to_source_id.clear()

    def __len__(self) -> int:
        return len(self._hits)


class CaseSheetStore:
    """Armazena e mescla a ficha estruturada do caso ao longo dos turnos de uma sessão."""

    def __init__(self, initial: FatosCaso | None = None) -> None:
        self._sheet: FatosCaso = initial or FatosCaso()

    @property
    def sheet(self) -> FatosCaso:
        return self._sheet

    def update(self, incoming: FatosCaso) -> FatosCaso:
        self._sheet = self._sheet.merge_with(incoming)
        return self._sheet

    def reset(self) -> None:
        self._sheet = FatosCaso()
