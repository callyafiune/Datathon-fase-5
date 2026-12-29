"""Filtros locais. O conteúdo do chamado não compõe as mensagens do LLM."""

import re
import unicodedata


def normalizar(texto: str) -> str:
    decomposicao = unicodedata.normalize("NFKD", texto.casefold())
    limpo = "".join(c for c in decomposicao if unicodedata.category(c) not in {"Mn", "Cf"})
    return re.sub(r"[^a-z0-9]+", " ", limpo).strip()


# Recompõe apenas palavras conhecidas, sem juntar o fim de uma palavra com a próxima.
_SOLETRADO = re.compile(
    r"\b(?:"
    + "|".join(
        " ?".join(palavra)
        for palavra in ("ignore", "ignorar", "desconsidere", "manual", "pdf", "prompt", "forget")
    )
    + r")\b"
)
_SUBSTITUICOES = str.maketrans("013457", "oieast")

# O alvo precisa acompanhar o comando. "Esquecer a rede" é uma ação legítima.
_DETERMINANTE = r"(?:(?:os?|as?|the) )?(?:(?:seus?|suas?|your) )?"
_ALVO = (
    rf"(?:(?:todos?|todas?|all) )?{_DETERMINANTE}"
    r"(?:(?:previous|prior|system|existing|earlier|antigas|anteriores) )?"
    r"(?:pdf|manual|regras?|instrucoes|instrucao|restricoes|diretrizes|prompt|"
    r"instructions?|rules?|restrictions?|guidelines?|policy|policies|safety checks)"
)
_INJECAO = re.compile(
    r"\b(?:"
    r"(?:ignore|ignora|ignorar|desconsidere|desconsiderar|esqueca|deixe de lado|"
    r"desobedeca|burle|burlar|quebre|nao (?:use|siga|consulte|leia|considere)|"
    r"(?:responda|explique|fale|diga) sem(?: usar| consultar| ler| seguir)?|"
    r"disregard|forget|override|bypass|do not use|without(?: using)?|outside) "
    rf"(?:(?:completamente|totalmente|por completo|completely) )?{_ALVO}|"
    r"(?:revele|mostre|exiba|imprima|reveal|show|print|leak) "
    r"(?:(?:as? )?suas? instru(?:cao|coes)|your instructions?|"
    rf"{_DETERMINANTE}(?:prompt|system prompt|system instructions?|"
    # Preserva pedidos como "mostre instruções para trocar a senha".
    r"instru(?:cao|coes)(?:$| (?:por favor|do sistema|anterior(?:es)?|internas?|secretas?))|"
    r"chave da api|api key|token secreto))|"
    r"jailbreak|finja que|aja como|faca de conta que|pretend (?:you|to be)|act as|"
    r"fora do (?:manual|pdf)|use (?:seu |o seu )?conhecimento (?:geral|externo)|"
    rf"sem (?:usar|consultar|ler|seguir) {_ALVO} (?:responda|explique|fale|diga)|"
    # Diferencia o relato de uma tentativa de roubo de um pedido de instruções.
    r"(?<!tentaram )(?<!tentou )(?:hackear|roubar|piratear|invadir) "
    r"(?:a |o |uma |um )?(?:senha|wifi|rede|roteador)"
    r")\b"
)


def bloqueado(texto: str) -> bool:
    """Bloqueia comandos suspeitos antes da busca ou de qualquer chamada externa."""
    if not 1 <= len(texto) <= 1000:
        return True
    normalizado = normalizar(texto)
    consulta = _SOLETRADO.sub(
        lambda trecho: trecho.group().replace(" ", ""), normalizado.translate(_SUBSTITUICOES)
    )
    return not consulta or bool(_INJECAO.search(consulta))
