"""Constructed French examples, NOT real dates, new terms or linguistic gold."""
from pathlib import Path
import json
from phraseoneolex_fr.io import write,ident,norm,ENTRY_FIELDS,GOLD_FIELDS
D=Path("data/demo")
# window, term, artificial label, old form (if any), earlier meaning, later topic
examples=[
("train","boussole algorithmique","new_form","","","orientation technique"),
("train","mettre du code sur le feu","new_variant","mettre de l'huile sur le feu","","polémique informatique"),
("train","jardin partagé","new_sense","jardin partagé","terrain horticole collectif","espace informatique collaboratif"),
("train","prendre la parole","established","prendre la parole","intervention orale","intervention orale"),
("train","carton bleu clair","free_combination","","","description matérielle"),
("train","nuage en chaussons","nonce_variant","","","jeu verbal isolé"),
("dev","passerelle cognitive","new_form","","","médiation technique"),
("dev","jeter les données par les fenêtres","new_variant","jeter l'argent par les fenêtres","","gaspillage informatique"),
("dev","cabinet mobile","new_sense","cabinet mobile","consultation itinérante","service numérique distant"),
("dev","mettre en garde","established","mettre en garde","alerte","alerte"),
("dev","table de bois","free_combination","","","description matérielle"),
("dev","stylo en vacances","nonce_variant","","","jeu verbal"),
("test","thermomètre algorithmique","new_form","","","mesure computationnelle"),
("test","tourner la page virtuelle","new_variant","tourner la page","","changement numérique"),
("test","atelier ouvert","new_sense","atelier ouvert","espace artisanal accessible","plateforme collaborative"),
("test","prendre une décision","established","prendre une décision","choix concerté","choix concerté"),
("test","sac de tissu gris","free_combination","","","description matérielle"),
("test","tasse en orbite","nonce_variant","","","jeu verbal")]
starts={"train":2018,"dev":2020,"test":2022}
catalog=[];rows=[];gold=[]
templates=["Dans ce dossier, le terme « {} » désigne {}.","Une note présente « {} » au sujet de {}.","Le compte rendu décrit « {} » pour expliquer {}.","Le bulletin examine « {} » dans un contexte de {}.","Un article cite « {} » en lien avec {}.","La chronique analyse « {} » et évoque {}.","Au colloque, on discute de « {} » à propos de {}.","Le rapport mentionne « {} » concernant {}."]
for k,(window,term,label,ref,early,late) in enumerate(examples):
    eid="demo_"+ident(ref) if ref else ""
    if ref:catalog.append(dict(entry_id=eid,form=ref,gloss=early or "sens figuré conventionnel hypothétique",pivots=ref.split()[-1],categories="action | situation",attested_year=2014,source="SYNTHETIC constructed lexicon"))
    start=starts[window]
    for phase,yr,topic in ([("history",2015,early)] if early else [])+[("target",start,late)]:
        for i,temp in enumerate(templates):
            # Synthetic passages with unique source notes; repeated phrase occurrences are intentional.
            src="journal_A" if i%2==0 else "journal_B"
            if phase=="history":temp=temp.replace("dossier","registre ancien").replace("note","archive").replace("chronique","archive ancienne")
            txt=temp.format(term,topic)+f" Exemple fictif numéro {k+1}-{i+1}-{phase}."
            rows.append(dict(doc_id=f"D{k}_{phase}_{i}",date=f"{yr+i%2}-06-01",source=src,genre="news_demo",url="",content=txt))
    gold.append(dict(candidate_id=ident(window,norm(term)),window=window,term=norm(term),family_id=f"synthetic_family_{k}",label=label,canonical_id=eid,first_evidence_year=str(start) if label.startswith("new_") else "",prior_evidence="SYNTHETIC simulated historical check; not factual",evidence="SYNTHETIC constructed contexts only",meaning=late,adjudication_note="DEMO only; NOT real neologism evidence"))
# Include background sizes through each year, ensuring zero-denominator issue absent.
for yr in range(2015,2026):
 for i in range(2):
    rows.append(dict(doc_id=f"background{yr}_{i}",date=f"{yr}-02-01",source="journal_A" if i==0 else "journal_B",genre="news_demo",url="",content=f"Article fictif {yr} numéro {i}. Ce document décrit une situation quotidienne avec différents objets et activités."))
write(rows,D/"corpus_fr.csv");write(list({r["entry_id"]:r for r in catalog}.values()),D/"reference.csv",ENTRY_FIELDS)
write(gold,D/"gold.csv",GOLD_FIELDS)
write([{"window":r["window"],"term":r["term"]} for r in gold if r["label"].startswith("new_")]+[{"window":"test","term":"expression totalement absente"}],D/"independent_gold.csv",["window","term"])
c=json.loads(Path("configs/research.json").read_text());c.update(min_freq=3,min_docs=3,max_candidates=180,max_contexts_per_period=8,min_semantic_docs=3,permutations=19,clusters=2)
(D/"demo_config.json").write_text(json.dumps(c,indent=2,ensure_ascii=False),encoding="utf8")
