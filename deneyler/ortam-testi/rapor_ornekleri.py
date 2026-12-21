"""Build three editable, one-page examples from the measured processing traces."""

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Cm, Pt, RGBColor

from ortam_olc import HERE, load


EXAMPLE_NAME = "Üç video işlem örneği"
SCENARIOS = {
    "K02": ("Kontrollü odada doğru alarm",
            "AIRTLab canlandırmasında kişiler arasında fiziksel müdahale görülür. Yayıncı etiketi şiddettir.",
            "Yüksek sahne skoru, hareket kontrolünden sonra korundu. Dört kişi kutusu üretildi ve dosya alarm verdi."),
    "K21": ("Tezgâh çevresinde kaçırılan alarm",
            "UBI-Fights mağaza kesitinde tezgâhın yanında fiziksel boğuşma görülür. Kesit şiddet etiketlidir.",
            "Ham skor alarm eşiğini aştı. Orta karede kişi kutusu üretilemedi. Kişi kuralı sahne skorunu 0,792’ye indirdi ve dosya alarm vermedi."),
    "N12": ("Kapalı girişte yanlış alarm",
            "SCFD normal kesitinde kapalı girişte yürüyen veya bekleyen kişiler görülür.",
            "Ham sahne skoru eşik üstünde kaldı. Üç kişi kutusu ve yüksek hareket enerjisi alarm koşullarını sağladı. Dosya normal etiketine rağmen alarm verdi."),
}


def numeric(value, places=3):
    return f"{value:.{places}f}".replace(".", ",")


def main():
    base = HERE / "ornekler"
    examples = load(base / "islem-izleri.json")["records"]
    if {row["id"] for row in examples} != SCENARIOS.keys():
        raise ValueError("Unexpected example trace IDs.")
    doc = Document()
    page = doc.sections[0]
    page.page_width = Cm(21)
    page.page_height = Cm(29.7)
    page.top_margin = page.bottom_margin = Cm(2.4)
    page.left_margin = page.right_margin = Cm(2.5)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(11)
    style.paragraph_format.space_after = Pt(5)
    style.paragraph_format.line_spacing = 1.12
    doc.styles["Title"].font.name = "Times New Roman"
    doc.styles["Title"].font.size = Pt(16)
    doc.styles["Title"].font.bold = True
    doc.styles["Title"].font.color.rgb = RGBColor(0, 0, 0)
    doc.styles["Caption"].font.name = "Times New Roman"
    doc.styles["Caption"].font.size = Pt(9)
    doc.styles["Caption"].font.italic = True

    for i, row in enumerate(examples):
        if i:
            doc.add_page_break()
        title, introduction, conclusion = SCENARIOS[row["id"]]
        doc.add_paragraph(title, "Title")
        doc.add_paragraph(introduction)
        image = doc.add_paragraph()
        image.alignment = WD_ALIGN_PARAGRAPH.CENTER
        image.add_run().add_picture(str(base / row["panel"]), width=Cm(15.8))
        doc.add_paragraph("A–C seçilen pencerenin ilk, orta ve son kareleridir. D, orta karenin uygulama çıktısıdır. Zamanlar video başlangıcına göredir.", "Caption")

        outcome = "Alarm" if row["result"]["has_attacker"] else "Alarm yok"
        selected = len(row["selected_frame_indices"])
        padded = row["classifier_frames"] - selected
        padding = f" Model için son kare {padded} kez tekrarlandı." if padded else ""
        items = (
            ("Kare seçimi", f"{numeric(row['fps'], 2)} FPS videodan her {row['sample_step']}. kare alındı. "
             f"{row['sampled']} örnekten {selected} kare seçildi.{padding}"),
            ("Ham sahne skoru", f"Model {row['classifier_frames']} RGB kareyi {row['classifier_size']} × {row['classifier_size']} boyutunda işledi. "
             f"ResNet50–BiLSTM–dikkat skoru {numeric(row['raw_score'])}."),
            ("Hareket kontrolü", f"Enerji {numeric(row['motion'], 2)}, hareket tabanı {numeric(row['motion_floor'], 2)}. "
             f"Kontrol sonrası skor {numeric(row['post_motion_score'])}."),
            ("Kişi ve iskelet kontrolü", f"Keypoint R-CNN {row['result']['person_count']} kişi kutusu üretti. "
             f"Kişi kuralı sonrası sahne skoru {numeric(row['result']['scene_threat'])}."),
            ("Dosya kararı", f"{outcome}. Alarm eşiği {numeric(row['threshold'], 2)}. "
             f"API’nin en yüksek kişi tehdit skoru {numeric(row['final_max_threat'])}."),
        )
        table = doc.add_table(rows=1, cols=2)
        table.style = "Table Grid"
        table.autofit = False
        table.columns[0].width = Cm(4.3)
        table.columns[1].width = Cm(11.7)
        for j, heading in enumerate(("İşlem adımı", "Bu videoda ölçülen çıktı")):
            cell = table.rows[0].cells[j]
            cell.width = (Cm(4.3), Cm(11.7))[j]
            cell.paragraphs[0].add_run(heading).bold = True
        for left, right in items:
            cells = table.add_row().cells
            cells[0].text, cells[1].text = left, right
            cells[0].width, cells[1].width = Cm(4.3), Cm(11.7)
        for table_row in table.rows:
            for cell in table_row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(3)
                    paragraph.paragraph_format.space_before = Pt(2)
                    for run in paragraph.runs:
                        run.font.size = Pt(10)

        tail = doc.add_paragraph(conclusion)
        tail.paragraph_format.space_before = Pt(8)
        r3d_outcome = "alarm verdi" if row["r3d18"]["alarm"] else "alarm vermedi"
        doc.add_paragraph(f"Aynı klip, kapalı alan R3D-18 modunda {r3d_outcome}. "
                          f"En yüksek skor {numeric(row['r3d18']['peak'])}, eşik 0,82.")
        doc.add_paragraph(f"Video kaynağı {row['source']}, {row['video']}. Ölçüm standart dosya analizi moduna aittir.", "Caption")

    doc.save(base / f"{EXAMPLE_NAME}.docx")


if __name__ == "__main__":
    main()
