# CLEAN-MAS Research Alignment

Bu dosya CLEAN-MAS makalesinin literatur icindeki yerini, arastirma
sorularini ve deney hizalamasini netlestirmek icin tutulur.

## 1. Ana Tez

CLEAN-MAS'in ana iddiasi "LLM her veri temizleme problemini daha iyi cozer"
olmamalidir. Bu iddia hem fazla genis hem de literaturde kismen denenmistir.

Daha guclu ve savunulabilir tez:

> LLM'ler tabular data cleaning icin faydali repair adaylari uretebilir; fakat
> bu adaylar dogrudan uygulanirsa zararli, no-op veya metric'i bozan islemler
> yapabilir. CLEAN-MAS, LLM repair adaylarini kapali operasyon kutuphanesi,
> downstream-aware verifier, repair ledger, memory/utility, pilot verifier ve
> fairness audit ile guvenli, olculebilir ve geri alinabilir hale getirir.

Bu nedenle CLEAN-MAS bir "maksimum F1 temizleyicisi" degil, bir
**risk-controlled LLM-assisted data cleaning framework** olarak yazilmalidir.

## 2. Literatur Matrisi

| Calisma | Ne yapiyor? | Guclu yani | Siniri | CLEAN-MAS farki |
|---|---|---|---|---|
| HoloClean | Veri temizlemeyi probabilistic inference problemi olarak kurar; integrity constraints, external knowledge ve istatistiksel sinyalleri birlestirir. | Cell-level repair ve probabilistic reasoning guclu. | LLM tabanli planning/verifier yok; downstream ML hedefi ana karar mekanizmasi degil. | CLEAN-MAS LLM adaylarini downstream verifier ve ledger ile kontrol eder. |
| BoostClean | Detection-repair kombinasyonlarini ML performansina gore ensemble/boosting ile secer. | Downstream accuracy hedefini merkeze alir. | LLM semantik planning yok; modern agent/verifier guvenligi yok. | CLEAN-MAS downstream hedefi LLM planning ile birlestirir ve red/no-op/rollback kaydi tutar. |
| Conformal Data Cleaning | Imputation + conformal prediction ile otomatik hata tespit/temizlik yapar. | Belirsizlik kalibrasyonu ve model-agnostic yaklasim. | LLM semantik repair adayi uretmez; closed repair verification mimarisi yok. | CLEAN-MAS LLM'i onerici olarak kullanip verifier ile kabul/red uretir. |
| ReClean | Repair tool secimini sequential decision/RL problemi olarak kurar; reward downstream validation performansidir. | Temizleme pipeline'ini sequential decision olarak ele alir. | LLM gerekcesi, semantic suggestion ve ledger tabanli audit zayif. | CLEAN-MAS RL yerine acik audit edilebilir LLM proposal + verifier karar zinciri sunar. |
| CleanAgent | LLM'i serbest kod yerine deklaratif data standardization API'leriyle sinirlar. | LLM riskini API kisitlamasi ile azaltir. | Daha cok standardization odakli; downstream verifier ve corruption-level metric yok. | CLEAN-MAS closed operation library fikrini downstream verifier ve cell-level corruption log ile genisletir. |
| LLMClean | LLM ile context model / OFD uretir ve data cleaning bilgisini otomatiklestirir. | LLM'i domain/context model uretmede kullanir. | Repair kabul kararini downstream ML hedefiyle sistematik test etmez. | CLEAN-MAS LLM'i repair adayi ve constraint suggestion uretici olarak kullanir, final karari verifier verir. |
| AutoDCWorkflow | LLM ile OpenRefine benzeri cleaning workflow uretir; answer/data/workflow kalitesi olcer. | Workflow kalitesini de metriklestirir. | Amac her zaman downstream ML guvenligi degil. | CLEAN-MAS workflow'dan cok repair karar guvenligi, rollback, harmful-candidate rejection ve fairness audit'e odaklanir. |
| Exploring LLM Agents for Cleaning Tabular ML Datasets | LLM + Python agent ile bozulmus Kaggle train verilerini temizleyip downstream ML performansini olcer. | CLEAN-MAS'e en yakin LLM-agent referansi. | LLM'in hangi adaylarinin neden reddedildigi, guvenlik katmanlari ve closed operation audit bizim kadar merkezde degil. | CLEAN-MAS'in farki: verifier-first mimari, harmful repair testi, without-verifier/downstream ablation, memory/utility ve fairness audit. |
| Cocoon / LLM semantic profiling | LLM semantik kurallarini istatistiksel profiling ile birlestirir. | Semantik kural uretimi guclu. | Repair kararinin downstream ML etkisi ve rollback guvenligi ana odak degil. | CLEAN-MAS semantic suggestion'i repair'den ayirir; riskli repair'i verifier'a baglar. |

## 3. Arastirma Sorulari

RQ1. LLM tarafindan onerilen repair adaylari, verifier olmadan uygulandiginda
zararli/no-op repair riskini artiriyor mu?

Beklenen karsilastirma:

- LLM Multi-agent without Verifier
- LLM Planner + Verifier
- LLM CLEAN-MAS Full

RQ2. Downstream objective gercekten gerekli mi, yoksa constraint reduction +
edit cost yeterli mi?

Beklenen karsilastirma:

- LLM CLEAN-MAS Full
- LLM CLEAN-MAS without Downstream Objective

RQ3. Repair memory ve operation utility, LLM'in ayni hatali/no-op repair'i
tekrar onermesini azaltiyor mu?

Beklenen karsilastirma:

- LLM CLEAN-MAS Full
- LLM CLEAN-MAS Full without Memory
- `llm_planner_trace.json` parse/failure/no-op/rejected pattern'leri

RQ4. CLEAN-MAS zararlı repair adaylarini yakalayabiliyor mu?

Beklenen kanit:

- `R-harmful-000` her seed icin reject olmali.
- Reject reason icinde `intentionally_harmful_candidate` veya downstream metric
  dususu gorunmeli.

RQ5. CLEAN-MAS veri kalitesini artirirken downstream fairness sinyallerini
bozuyor mu?

Beklenen tablo:

- `fairness_audit.csv`
- `fairness_summary.csv`
- sensitive group macro-F1 disparity

RQ6. LLM'in katki yaptigi durumlar hangi hata tiplerinde ortaya cikiyor?

Beklenen analiz:

- missing value
- categorical inconsistency
- semantic category noise
- numeric outlier / unit mismatch
- duplicate row
- duplicate conflict
- label noise flagging

## 4. Deney Hizalamasi

Ana deney tablosunda su methodlar korunmalidir:

1. Clean Train Reference
2. No Cleaning Dirty
3. Standard Cleaning
4. Single Agent without Verifier
5. Multi-agent without Verifier
6. Deterministic Planner + Verifier
7. CLEAN-MAS without Downstream Objective
8. CLEAN-MAS Full
9. LLM Single Agent without Verifier
10. LLM Multi-agent without Verifier
11. LLM Planner + Verifier
12. LLM CLEAN-MAS without Downstream Objective
13. LLM CLEAN-MAS Full
14. LLM CLEAN-MAS Full without Memory

Makaledeki yorum sirasi F1 tablosundan once guvenlik/audit tablosuna
dayanmalidir:

1. Invalid/no-op/reject/rollback oranlari
2. Harmful repair rejection
3. Downstream objective ablation
4. Cell-level repair F1
5. Macro-F1 / AUC
6. Fairness audit
7. Runtime ve LLM call/failure maliyeti

## 5. Corruption Senaryolari

V2.5 sonrasi corruption seti sadece kolay missing/case variant hatalariyla
sinirli kalmamalidir. Aksi halde LLM'in semantik tarafi test edilmez.

Kontrollu corruption aileleri:

| Error type | Neden gerekli? | Beklenen repair/davranis |
|---|---|---|
| missing_value | Klasik cleaning baseline. | impute_missing |
| categorical_inconsistency | Format/case varyantlarini test eder. | standardize_category |
| semantic_category_noise | Deger gecerli gorunur ama anlami yanlistir. | Her zaman repair edilmemeli; verifier/sanitizer temkinli olmali. |
| numeric_outlier | Basit numeric repair testi. | cap_outliers |
| unit_mismatch | Numeric olarak gecerli ama olcek yanlis. | cap_outliers veya verifier rejection; audit edilmeli. |
| duplicate_row | Row-level repair testi. | remove_duplicates |
| duplicate_conflict | Ayni feature, farkli label gibi riskli durum. | Otomatik silme yerine temkinli davranis. |
| label_noise | Repair degil detection/flagging problemi. | flag_label_noise; repair F1'e karistirilmamali. |

## 6. Basari Kriteri

Bu calisma basarili sayilmak icin her dataset'te en yuksek Macro-F1'i almak
zorunda degildir. Basarili sayilmasi icin:

- Verifier zararlı adayi reddetmeli.
- Without verifier daha riskli davranis gostermeli veya en azindan daha az
  audit edilebilir olmali.
- Downstream objective ablation'i anlamli fark uretmeli.
- Cell-level log ve ledger sayesinde repair karar zinciri aciklanabilmeli.
- LLM failure/parse/no-op durumlari saklanmamalı, tabloya alinmali.
- Fairness audit sonucu raporlanmali.

En guclu paper mesaji:

> CLEAN-MAS, LLM tabular data cleaning'i kontrolsuz otomasyondan cikarip,
> downstream-aware, auditable ve risk-controlled bir repair decision sistemine
> donusturur.

## 7. Kullanilan Temel Kaynaklar

- HoloClean: https://arxiv.org/abs/1702.00820
- BoostClean: https://arxiv.org/abs/1711.01299
- Conformal Data Cleaning: https://proceedings.mlr.press/v238/jager24a.html
- ReClean: https://www.wis.ewi.tudelft.nl/assets/files/dbml2024/DBML24_paper_11.pdf
- CleanAgent: https://huggingface.co/papers/2403.08291
- LLMClean: https://arxiv.org/abs/2404.18681
- AutoDCWorkflow: https://arxiv.org/abs/2412.06724
- Exploring LLM Agents for Cleaning Tabular ML Datasets: https://arxiv.org/abs/2503.06664
- Cocoon semantic profiling: https://arxiv.org/abs/2404.12552
