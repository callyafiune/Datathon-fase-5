"""Gera o manual autoral do roteador fictício Nexo R1, com uma página por tema."""

from pathlib import Path

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A5
from reportlab.lib.utils import simpleSplit
from reportlab.pdfgen.canvas import Canvas

PAGINAS = [
    (
        "Conexão à internet",
        (
            "Internet sem conexão",
            "Se o Wi-Fi está conectado, mas não há internet, confira o cabo entre o modem "
            "e a porta WAN do Nexo R1. Encaixe as duas pontas até ouvir um clique. Teste "
            "a navegação em outro aparelho. Se nenhum acessar a internet, consulte a operadora.",
        ),
        (
            "Reinicialização do roteador",
            "Para reiniciar o roteador, retire a fonte da tomada, aguarde 30 segundos "
            "e ligue-a novamente. Espere até dois minutos pela conexão. Não pressione "
            "o botão de restauração, pois ele apaga as configurações.",
        ),
    ),
    (
        "Rede Wi-Fi",
        (
            "Wi-Fi não aparece",
            "Se o nome da rede Wi-Fi não aparece, aproxime o aparelho do roteador. "
            "Confira se a luz Wi-Fi está acesa. Se estiver apagada, pressione o botão "
            "Wi-Fi por dois segundos. Atualize a lista de redes no aparelho.",
        ),
        (
            "Sinal fraco ou instável",
            "Para melhorar um sinal fraco ou uma conexão que cai, coloque o roteador "
            "em uma posição alta e central, longe de metal e de fornos de micro-ondas. "
            "Use a rede de 2,4 GHz para atravessar paredes ou a de 5 GHz perto do roteador.",
        ),
    ),
    (
        "Painel e senha",
        (
            "Acesso ao painel",
            "Conecte o aparelho à rede do Nexo R1. Digite no navegador o endereço de "
            "administração impresso na etiqueta do roteador. Use a credencial do painel "
            "somente nessa página local. Nunca a envie ao suporte.",
        ),
        (
            "Alteração da senha do Wi-Fi",
            "Para trocar a senha do Wi-Fi, abra o painel do roteador e selecione Rede "
            "sem fio e depois Segurança. Defina uma senha exclusiva com pelo menos "
            "16 caracteres, salve a mudança e reconecte os aparelhos com a nova senha.",
        ),
    ),
    (
        "Indicadores luminosos",
        (
            "Luz de internet vermelha",
            "A luz de internet vermelha indica falha no acesso à operadora. Confira "
            "a conexão da porta WAN e reinicie o modem. Aguarde dois minutos. Se a luz "
            "continuar vermelha, contate a operadora e informe a cor do indicador.",
        ),
        (
            "Luzes apagadas",
            "Se todas as luzes estiverem apagadas, confira se a fonte original está "
            "conectada e se o interruptor está ligado. Teste outra tomada em boas condições. "
            "Se o roteador não ligar, solicite assistência. Não abra o equipamento.",
        ),
    ),
    (
        "Dispositivos e cabos",
        (
            "Conexão por cabo",
            "Para conectar um computador por cabo, ligue o cabo de rede a uma porta LAN "
            "e à entrada de rede do computador. Ative a configuração automática de IP. "
            "Se a luz da porta não acender, teste outra porta LAN e outro cabo.",
        ),
        (
            "Apenas um aparelho não conecta",
            "Se apenas um aparelho não conecta ao Wi-Fi, desligue o modo avião e ative "
            "o Wi-Fi no aparelho. Selecione a rede salva, escolha Esquecer e conecte-se "
            "novamente. Digite a senha somente no próprio aparelho.",
        ),
    ),
]


def gerar(destino: Path) -> None:
    destino.parent.mkdir(exist_ok=True, parents=True)
    pdf = Canvas(str(destino), pagesize=A5, invariant=1)
    pdf.setTitle("Nexo R1 | Manual de suporte")
    pdf.setAuthor("Datathon de Engenharia de Machine Learning")
    largura, altura = A5
    azul, verde, tinta = map(HexColor, ("#102F47", "#057B68", "#213D4A"))
    for pagina, (titulo, primeiro, segundo) in enumerate(PAGINAS, 1):
        pdf.setFillColor(azul)
        pdf.rect(0, altura - 148, largura, 148, fill=1, stroke=0)
        pdf.setFillColor(HexColor("#76E3C7"))
        pdf.setFont("Helvetica-Bold", 11)
        pdf.drawString(32, altura - 40, f"NEXO R1    /    MANUAL DE SUPORTE      {pagina:02d}")
        pdf.setFont("Helvetica-Bold", 25)
        pdf.setFillColor(HexColor("#FFFFFF"))
        pdf.drawString(32, altura - 100, titulo)
        for y, (subtitulo, corpo) in zip(
            (altura - 205, altura - 393), (primeiro, segundo), strict=True
        ):
            pdf.setFillColor(verde)
            pdf.setFont("Helvetica-Bold", 15)
            pdf.drawString(32, y, "## " + subtitulo)
            pdf.setFillColor(tinta)
            pdf.setFont("Helvetica", 12)
            for linha in simpleSplit(corpo, "Helvetica", 12, largura - 64):
                y -= 20
                pdf.drawString(32, y - 6, linha)
        for i in range(len(PAGINAS)):
            pdf.setFillColor(verde if i + 1 == pagina else HexColor("#D4E7E4"))
            pdf.rect(32 + 72 * i, 32, 66, 4, fill=1, stroke=0)
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    gerar(Path("manual/manual.pdf"))
