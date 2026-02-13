"""
Response Generation for Model Evaluation

Generates responses from multiple LLMs for a set of Azerbaijani evaluation
questions. These responses are then used to compute evaluation metrics.

Supported model backends:
- HuggingFace Transformers (local models)
- Perplexity AI API
- Replicate API

The evaluation set consists of 100 diverse questions in Azerbaijani covering
topics from daily life, technology, science, culture, and more.
"""

import argparse
import json

import pandas as pd
from tqdm import tqdm

# fmt: off
EVALUATION_QUESTIONS = [
    "Pizza necə hazırlanır?",
    "Sağlam qalmağın yolları nələrdir?",
    "Kitab oxumağın faydaları nələrdir?",
    "Vaxtını effektiv idarə etmək üçün nə etmək lazımdır?",
    "Yaxşı fotoşəkil çəkmək üçün nələrə diqqət etmək lazımdır?",
    "Stressi azaltmaq üçün nə etmək olar?",
    "Yaddaşı gücləndirmək üçün hansı tədbirlər görülməlidir?",
    "Evdə enerji qənaəti necə edilə bilər?",
    "Rəqəmsal əsərlərin hüquqi müdafiəsi necə təmin edilə bilər?",
    "Dünyanın ən qədim şəhərləri hansılardır və onların tarixi nədir?",
    "Ən məşhur İtalyan yeməkləri hansılardır?",
    "İdeal bir səhər rutini necə olmalıdır?",
    "Evdəki hava keyfiyyətini yaxşılaşdırmaq üçün nə etmək olar?",
    "Uşaqlarda oxumağa marağı necə artırmaq olar?",
    "Qlobal istiləşmə ilə mübarizə üçün hansı addımlar atıla bilər?",
    "Zehni sağlamlıq üçün hansı fəaliyyətlər tövsiyə edilir?",
    "İdmanın fərdi sağlamlığa faydaları nələrdir?",
    "Təmizləmə məhsulları seçərkən nələrə diqqət etmək lazımdır?",
    "Uğurlu bir müsahibə üçün hansı hazırlıqlar edilməlidir?",
    "Qısa müddətdə yeni bir dil öyrənməyin ən effektiv yolları nələrdir?",
    "İş və şəxsi həyat arasında balans necə saxlanılmalıdır?",
    "Sağlam bir qidalanma planı necə hazırlanmalıdır?",
    "Şəhər mühitində yaşayarkən stressi azaltmaq üçün nə edilə bilər?",
    "Yaxşı bir liderin xüsusiyyətləri nələrdir?",
    "Qəhvənin insan sağlamlığına təsiri nədir?",
    "İnternetdə təhlükəsizlik necə təmin edilə bilər?",
    "Dünya ətrafında səyahət etmək üçün ən yaxşı vaxt nə vaxtdır?",
    "Yerli məhsulları dəstəkləməyin əhəmiyyəti nədir?",
    "Bitkilərin evdə yetişdirilməsinin faydaları nələrdir?",
    "Qarşılıqlı hörmətli əlaqələr qurmaq üçün nə etmək lazımdır?",
    "İnkişaf etmiş ölkələrdə təhsil sisteminin xüsusiyyətləri nələrdir?",
    "Effektiv zaman idarəetmə üçün hansı tətbiqlər istifadə edilə bilər?",
    "Kompüter oyunlarının uşaqlar üzərindəki təsiri nədir?",
    "Fərdi inkişaf üçün ən yaxşı kitablar hansılardır?",
    "İş yerində motivasiyanı artırmaq üçün nə etmək lazımdır?",
    "İqlim dəyişikliyi ilə mübarizədə fərdi rol nədir?",
    "Şəxsi maliyyəni idarə etmənin ən yaxşı yolları hansılardır?",
    "Sağlam bir cəmiyyət qurmaq üçün hansı addımlar atılmalıdır?",
    "Müasir texnologiyaların təhsilə təsiri nədir?",
    "Qarışıq mədəniyyətlərdə yaşamaq üçün nə bilmək lazımdır?",
    "Təbiətlə vaxt keçirməyin sağlamlığa faydaları nələrdir?",
    "Yüksək performanslı komandalar yaratmaq üçün nə etmək lazımdır?",
    "Vegan qidalanma nədir və faydaları nələrdir?",
    "Enerji qənaətli texnologiyalar hansılardır?",
    "Karyera dəyişikliyi üçün ən yaxşı strategiyalar nələrdir?",
    "Qlobal mədəniyyətlər arasında dialoq necə qurulur?",
    "Sosial media marketinginin biznesə təsiri nədir?",
    "Yaradıcılığı artırmaq üçün hansı üsullar var?",
    "Uzunmüddətli məqsədlərə necə nail olmaq olar?",
    "Elektron ticarətin gələcəyi necə görünür?",
    "Su istifadəsini optimallaşdırmaq üçün nə etmək lazımdır?",
    "Dünyanın ən populyar musiqi janrları hansılardır?",
    "Yeni mədəniyyətləri öyrənməyin faydaları nələrdir?",
    "Fərdi sağlamlığa ən böyük təhdid nədir?",
    "Qida israfını azaltmaq üçün nə etmək lazımdır?",
    "Gənclər arasında liderlik bacarıqlarını inkişaf etdirmək üçün nə edilə bilər?",
    "Sosial şəbəkələrdə təhlükəsizlik necə təmin edilə bilər?",
    "Məktəblərdə sağlam qidalanma təşviqinin əhəmiyyəti nədir?",
    "Dünya səyahəti planlaşdırarkən nələrə diqqət etmək lazımdır?",
    "İşgüzar danışıqlarda uğur qazanmaq üçün əsas qaydalar nələrdir?",
    "Ən effektiv stress idarəetmə texnikaları hansılardır?",
    "Müasir şəhərləşmənin ekoloji problemlərə təsiri nədir?",
    "Kompüter viruslarından qorunmaq üçün nə etmək lazımdır?",
    "Uzun müddətli motivasiyanı necə qorumaq olar?",
    "Daxili dizaynda ən yeni trendlər hansılardır?",
    "Uşaqlarda məsuliyyət hissini necə inkişaf etdirmək olar?",
    "Fiziki aktivlik olmadan sağlamlığı necə qorumaq olar?",
    "Dünya ədəbiyyatında ən təsirli əsərlər hansılardır?",
    "Elektrik avtomobillərinin gələcəyi necə görünür?",
    "Günlük rutində meditasiyanı necə inteqrasiya etmək olar?",
    "İş yerində konfliktləri həll etməyin ən yaxşı yolları hansılardır?",
    "Qida alerjilərini necə idarə etmək olar?",
    "İnternetdə şəxsi məlumatların qorunması üçün ən yaxşı praktikalar nələrdir?",
    "Rəqəmsal marketinqin kiçik bizneslər üçün faydaları nələrdir?",
    "Uşaqlar üçün ən yaxşı təhsil metodları hansılardır?",
    "Avtomobil texnologiyalarındakı son yeniliklər nələrdir?",
    "Müxtəlif mədəniyyətlərdə bayram ənənələri nələrdən ibarətdir?",
    "Fərdi maliyyə planlaşdırmasında vacib elementlər nələrdir?",
    "Ən yaxşı vaxt idarəetmə alətləri hansılardır?",
    "Qlobal iqtisadiyyatda ən çox təsir göstərən faktorlar hansılardır?",
    "Sosial şəbəkələrdə məşhurlaşmaq üçün strategiyalar nələrdir?",
    "Səyahət zamanı sağlamlığı qorumaq üçün ən yaxşı tövsiyələr nələrdir?",
    "Məktəbdən kənar təhsilin əhəmiyyəti nədir?",
    "Daxili motivasiya necə inkişaf etdirilə bilər?",
    "Qlobal səhiyyə problemləri və onların həlli yolları nələrdir?",
    "Kitab oxumağın psixoloji sağlamlığa təsirləri nələrdir?",
    "Ən populyar musiqi alətləri hansılardır və necə oynanılır?",
    "Yeni başlayanlar üçün fotoqrafiya öyrənmək üçün nələrə diqqət etmək lazımdır?",
    "Ən effektiv öyrənmə taktikaları hansılardır?",
    "Təbiəti qorumaq üçün fərdi tədbirlər nələr ola bilər?",
    "Uşaqlar üçün texnologiya təhsilinin faydaları nələrdir?",
    "Karyera dəyişikliyi zamanı nəzərə alınmalı əsas məqamlar nələrdir?",
    "İşgüzar danışıqlarda psixoloji üstünlük qazanmaq üçün yollar nələrdir?",
    "Ekoloji təmiz məhsulların istehsalı necə artırıla bilər?",
    "Rəqəmsal sənədləşdirmənin iş mühitindəki önəmi nədir?",
    "Müasir incəsənət nümunələrinin cəmiyyətə təsiri nələrdir?",
    "Sağlam qidalanmaq üçün ən yaxşı mətbəx alətləri hansılardır?",
    "Gələcək texnologiyaların ictimai həyatımıza təsirləri nələr ola bilər?",
    "Saatların tarixi və onların inkişafı necə olub?",
    "Yeni biznes qurmaq üçün nəzərə alınmalı risklər nələrdir?",
]
# fmt: on


def generate_with_hf(model_name: str, questions: list, **kwargs) -> list:
    """Generate responses using a HuggingFace model."""
    import torch
    from transformers import pipeline

    print(f"Loading model: {model_name}")
    pipe = pipeline(
        "text-generation", model=model_name, torch_dtype=torch.float16, device_map="auto"
    )

    responses = []
    for question in tqdm(questions, desc=f"Generating ({model_name})"):
        prompt = format_prompt(question)
        output = pipe(prompt, max_new_tokens=512, do_sample=True, temperature=0.7)
        response = output[0]["generated_text"]
        # Extract answer after the prompt
        if "### Cavab:" in response:
            response = response.split("### Cavab:")[-1].strip()
        responses.append(response)

    return responses


def format_prompt(question: str) -> str:
    """Format question using Alpaca-style Azerbaijani prompt."""
    base_instruction = (
        "Aşağıda tapşırığı təsvir edən təlimat və əlavə kontekst təmin edən "
        "giriş verilmiştir. Sorğunu uyğun şəkildə tamamlayan cavab yazın."
    )
    return f"""{base_instruction}

### Təlimat:
{question}

### Cavab:
"""


def main(args):
    questions = EVALUATION_QUESTIONS

    if args.model_type == "hf":
        responses = generate_with_hf(args.model_name, questions)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    # Save responses
    df = pd.DataFrame({"prompt": questions, args.model_name: responses})

    if args.append_to and pd.io.common.file_exists(args.append_to):
        existing_df = pd.read_csv(args.append_to)
        existing_df[args.model_name] = responses
        existing_df.to_csv(args.append_to, index=False)
        print(f"Appended responses to {args.append_to}")
    else:
        output_path = args.append_to or "responses.csv"
        df.to_csv(output_path, index=False)
        print(f"Saved responses to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate evaluation responses")
    parser.add_argument(
        "--model-name",
        type=str,
        required=True,
        help="Model name (HF model ID or API model name)",
    )
    parser.add_argument(
        "--model-type",
        type=str,
        default="hf",
        choices=["hf"],
        help="Model backend type",
    )
    parser.add_argument("--append-to", type=str, help="Append to existing CSV file")
    args = parser.parse_args()
    main(args)
