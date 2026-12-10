"""Complete official arXiv domain & subject catalog (8 major fields + 155 subjects)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Domain:
    key: str
    label: str
    description: str
    group: str
    oai_sets: tuple[str, ...]
    categories: tuple[str, ...]
    featured: bool = False


# 155 official leaf arXiv subjects: (code, name, archive_group, oai_set_spec).
_SUBJECTS: tuple[tuple[str, str, str, str], ...] = (
    ("cs.AI", "Artificial Intelligence", "Computer Science", "cs:cs:AI"),
    ("cs.AR", "Hardware Architecture", "Computer Science", "cs:cs:AR"),
    ("cs.CC", "Computational Complexity", "Computer Science", "cs:cs:CC"),
    ("cs.CE", "Computational Engineering, Finance, and Science", "Computer Science", "cs:cs:CE"),
    ("cs.CG", "Computational Geometry", "Computer Science", "cs:cs:CG"),
    ("cs.CL", "Computation and Language", "Computer Science", "cs:cs:CL"),
    ("cs.CR", "Cryptography and Security", "Computer Science", "cs:cs:CR"),
    ("cs.CV", "Computer Vision and Pattern Recognition", "Computer Science", "cs:cs:CV"),
    ("cs.CY", "Computers and Society", "Computer Science", "cs:cs:CY"),
    ("cs.DB", "Databases", "Computer Science", "cs:cs:DB"),
    ("cs.DC", "Distributed, Parallel, and Cluster Computing", "Computer Science", "cs:cs:DC"),
    ("cs.DL", "Digital Libraries", "Computer Science", "cs:cs:DL"),
    ("cs.DM", "Discrete Mathematics", "Computer Science", "cs:cs:DM"),
    ("cs.DS", "Data Structures and Algorithms", "Computer Science", "cs:cs:DS"),
    ("cs.ET", "Emerging Technologies", "Computer Science", "cs:cs:ET"),
    ("cs.FL", "Formal Languages and Automata Theory", "Computer Science", "cs:cs:FL"),
    ("cs.GL", "General Literature", "Computer Science", "cs:cs:GL"),
    ("cs.GR", "Graphics", "Computer Science", "cs:cs:GR"),
    ("cs.GT", "Computer Science and Game Theory", "Computer Science", "cs:cs:GT"),
    ("cs.HC", "Human-Computer Interaction", "Computer Science", "cs:cs:HC"),
    ("cs.IR", "Information Retrieval", "Computer Science", "cs:cs:IR"),
    ("cs.IT", "Information Theory", "Computer Science", "cs:cs:IT"),
    ("cs.LG", "Machine Learning", "Computer Science", "cs:cs:LG"),
    ("cs.LO", "Logic in Computer Science", "Computer Science", "cs:cs:LO"),
    ("cs.MA", "Multiagent Systems", "Computer Science", "cs:cs:MA"),
    ("cs.MM", "Multimedia", "Computer Science", "cs:cs:MM"),
    ("cs.MS", "Mathematical Software", "Computer Science", "cs:cs:MS"),
    ("cs.NA", "Numerical Analysis", "Computer Science", "cs:cs:NA"),
    ("cs.NE", "Neural and Evolutionary Computing", "Computer Science", "cs:cs:NE"),
    ("cs.NI", "Networking and Internet Architecture", "Computer Science", "cs:cs:NI"),
    ("cs.OH", "Other Computer Science", "Computer Science", "cs:cs:OH"),
    ("cs.OS", "Operating Systems", "Computer Science", "cs:cs:OS"),
    ("cs.PF", "Performance", "Computer Science", "cs:cs:PF"),
    ("cs.PL", "Programming Languages", "Computer Science", "cs:cs:PL"),
    ("cs.RO", "Robotics", "Computer Science", "cs:cs:RO"),
    ("cs.SC", "Symbolic Computation", "Computer Science", "cs:cs:SC"),
    ("cs.SD", "Sound", "Computer Science", "cs:cs:SD"),
    ("cs.SE", "Software Engineering", "Computer Science", "cs:cs:SE"),
    ("cs.SI", "Social and Information Networks", "Computer Science", "cs:cs:SI"),
    ("cs.SY", "Systems and Control", "Computer Science", "cs:cs:SY"),
    ("econ.EM", "Econometrics", "Economics", "econ:econ:EM"),
    ("econ.GN", "General Economics", "Economics", "econ:econ:GN"),
    ("econ.TH", "Theoretical Economics", "Economics", "econ:econ:TH"),
    ("eess.AS", "Audio and Speech Processing", "Electrical Engineering & Systems", "eess:eess:AS"),
    ("eess.IV", "Image and Video Processing", "Electrical Engineering & Systems", "eess:eess:IV"),
    ("eess.SP", "Signal Processing", "Electrical Engineering & Systems", "eess:eess:SP"),
    ("eess.SY", "Systems and Control", "Electrical Engineering & Systems", "eess:eess:SY"),
    ("math.AC", "Commutative Algebra", "Mathematics", "math:math:AC"),
    ("math.AG", "Algebraic Geometry", "Mathematics", "math:math:AG"),
    ("math.AP", "Analysis of PDEs", "Mathematics", "math:math:AP"),
    ("math.AT", "Algebraic Topology", "Mathematics", "math:math:AT"),
    ("math.CA", "Classical Analysis and ODEs", "Mathematics", "math:math:CA"),
    ("math.CO", "Combinatorics", "Mathematics", "math:math:CO"),
    ("math.CT", "Category Theory", "Mathematics", "math:math:CT"),
    ("math.CV", "Complex Variables", "Mathematics", "math:math:CV"),
    ("math.DG", "Differential Geometry", "Mathematics", "math:math:DG"),
    ("math.DS", "Dynamical Systems", "Mathematics", "math:math:DS"),
    ("math.FA", "Functional Analysis", "Mathematics", "math:math:FA"),
    ("math.GM", "General Mathematics", "Mathematics", "math:math:GM"),
    ("math.GN", "General Topology", "Mathematics", "math:math:GN"),
    ("math.GR", "Group Theory", "Mathematics", "math:math:GR"),
    ("math.GT", "Geometric Topology", "Mathematics", "math:math:GT"),
    ("math.HO", "History and Overview", "Mathematics", "math:math:HO"),
    ("math.IT", "Information Theory", "Mathematics", "math:math:IT"),
    ("math.KT", "K-Theory and Homology", "Mathematics", "math:math:KT"),
    ("math.LO", "Logic", "Mathematics", "math:math:LO"),
    ("math.MG", "Metric Geometry", "Mathematics", "math:math:MG"),
    ("math.MP", "Mathematical Physics", "Mathematics", "math:math:MP"),
    ("math.NA", "Numerical Analysis", "Mathematics", "math:math:NA"),
    ("math.NT", "Number Theory", "Mathematics", "math:math:NT"),
    ("math.OA", "Operator Algebras", "Mathematics", "math:math:OA"),
    ("math.OC", "Optimization and Control", "Mathematics", "math:math:OC"),
    ("math.PR", "Probability", "Mathematics", "math:math:PR"),
    ("math.QA", "Quantum Algebra", "Mathematics", "math:math:QA"),
    ("math.RA", "Rings and Algebras", "Mathematics", "math:math:RA"),
    ("math.RT", "Representation Theory", "Mathematics", "math:math:RT"),
    ("math.SG", "Symplectic Geometry", "Mathematics", "math:math:SG"),
    ("math.SP", "Spectral Theory", "Mathematics", "math:math:SP"),
    ("math.ST", "Statistics Theory", "Mathematics", "math:math:ST"),
    ("astro-ph.CO", "Cosmology and Nongalactic Astrophysics", "Physics", "physics:astro-ph:CO"),
    ("astro-ph.EP", "Earth and Planetary Astrophysics", "Physics", "physics:astro-ph:EP"),
    ("astro-ph.GA", "Astrophysics of Galaxies", "Physics", "physics:astro-ph:GA"),
    ("astro-ph.HE", "High Energy Astrophysical Phenomena", "Physics", "physics:astro-ph:HE"),
    (
        "astro-ph.IM",
        "Instrumentation and Methods for Astrophysics",
        "Physics",
        "physics:astro-ph:IM",
    ),
    ("astro-ph.SR", "Solar and Stellar Astrophysics", "Physics", "physics:astro-ph:SR"),
    (
        "cond-mat.dis-nn",
        "Disordered Systems and Neural Networks",
        "Physics",
        "physics:cond-mat:dis-nn",
    ),
    (
        "cond-mat.mes-hall",
        "Mesoscale and Nanoscale Physics",
        "Physics",
        "physics:cond-mat:mes-hall",
    ),
    ("cond-mat.mtrl-sci", "Materials Science", "Physics", "physics:cond-mat:mtrl-sci"),
    ("cond-mat.other", "Other Condensed Matter", "Physics", "physics:cond-mat:other"),
    ("cond-mat.quant-gas", "Quantum Gases", "Physics", "physics:cond-mat:quant-gas"),
    ("cond-mat.soft", "Soft Condensed Matter", "Physics", "physics:cond-mat:soft"),
    ("cond-mat.stat-mech", "Statistical Mechanics", "Physics", "physics:cond-mat:stat-mech"),
    ("cond-mat.str-el", "Strongly Correlated Electrons", "Physics", "physics:cond-mat:str-el"),
    ("cond-mat.supr-con", "Superconductivity", "Physics", "physics:cond-mat:supr-con"),
    ("gr-qc", "General Relativity and Quantum Cosmology", "Physics", "physics:gr-qc"),
    ("hep-ex", "High Energy Physics - Experiment", "Physics", "physics:hep-ex"),
    ("hep-lat", "High Energy Physics - Lattice", "Physics", "physics:hep-lat"),
    ("hep-ph", "High Energy Physics - Phenomenology", "Physics", "physics:hep-ph"),
    ("hep-th", "High Energy Physics - Theory", "Physics", "physics:hep-th"),
    ("math-ph", "Mathematical Physics", "Physics", "physics:math-ph"),
    ("nlin.AO", "Adaptation and Self-Organizing Systems", "Physics", "physics:nlin:AO"),
    ("nlin.CD", "Chaotic Dynamics", "Physics", "physics:nlin:CD"),
    ("nlin.CG", "Cellular Automata and Lattice Gases", "Physics", "physics:nlin:CG"),
    ("nlin.PS", "Pattern Formation and Solitons", "Physics", "physics:nlin:PS"),
    ("nlin.SI", "Exactly Solvable and Integrable Systems", "Physics", "physics:nlin:SI"),
    ("nucl-ex", "Nuclear Experiment", "Physics", "physics:nucl-ex"),
    ("nucl-th", "Nuclear Theory", "Physics", "physics:nucl-th"),
    ("physics.acc-ph", "Accelerator Physics", "Physics", "physics:physics:acc-ph"),
    ("physics.ao-ph", "Atmospheric and Oceanic Physics", "Physics", "physics:physics:ao-ph"),
    ("physics.app-ph", "Applied Physics", "Physics", "physics:physics:app-ph"),
    ("physics.atm-clus", "Atomic and Molecular Clusters", "Physics", "physics:physics:atm-clus"),
    ("physics.atom-ph", "Atomic Physics", "Physics", "physics:physics:atom-ph"),
    ("physics.bio-ph", "Biological Physics", "Physics", "physics:physics:bio-ph"),
    ("physics.chem-ph", "Chemical Physics", "Physics", "physics:physics:chem-ph"),
    ("physics.class-ph", "Classical Physics", "Physics", "physics:physics:class-ph"),
    ("physics.comp-ph", "Computational Physics", "Physics", "physics:physics:comp-ph"),
    (
        "physics.data-an",
        "Data Analysis, Statistics and Probability",
        "Physics",
        "physics:physics:data-an",
    ),
    ("physics.ed-ph", "Physics Education", "Physics", "physics:physics:ed-ph"),
    ("physics.flu-dyn", "Fluid Dynamics", "Physics", "physics:physics:flu-dyn"),
    ("physics.gen-ph", "General Physics", "Physics", "physics:physics:gen-ph"),
    ("physics.geo-ph", "Geophysics", "Physics", "physics:physics:geo-ph"),
    ("physics.hist-ph", "History and Philosophy of Physics", "Physics", "physics:physics:hist-ph"),
    ("physics.ins-det", "Instrumentation and Detectors", "Physics", "physics:physics:ins-det"),
    ("physics.med-ph", "Medical Physics", "Physics", "physics:physics:med-ph"),
    ("physics.optics", "Optics", "Physics", "physics:physics:optics"),
    ("physics.plasm-ph", "Plasma Physics", "Physics", "physics:physics:plasm-ph"),
    ("physics.pop-ph", "Popular Physics", "Physics", "physics:physics:pop-ph"),
    ("physics.soc-ph", "Physics and Society", "Physics", "physics:physics:soc-ph"),
    ("physics.space-ph", "Space Physics", "Physics", "physics:physics:space-ph"),
    ("quant-ph", "Quantum Physics", "Physics", "physics:quant-ph"),
    ("q-bio.BM", "Biomolecules", "Quantitative Biology", "q-bio:q-bio:BM"),
    ("q-bio.CB", "Cell Behavior", "Quantitative Biology", "q-bio:q-bio:CB"),
    ("q-bio.GN", "Genomics", "Quantitative Biology", "q-bio:q-bio:GN"),
    ("q-bio.MN", "Molecular Networks", "Quantitative Biology", "q-bio:q-bio:MN"),
    ("q-bio.NC", "Neurons and Cognition", "Quantitative Biology", "q-bio:q-bio:NC"),
    ("q-bio.OT", "Other Quantitative Biology", "Quantitative Biology", "q-bio:q-bio:OT"),
    ("q-bio.PE", "Populations and Evolution", "Quantitative Biology", "q-bio:q-bio:PE"),
    ("q-bio.QM", "Quantitative Methods", "Quantitative Biology", "q-bio:q-bio:QM"),
    ("q-bio.SC", "Subcellular Processes", "Quantitative Biology", "q-bio:q-bio:SC"),
    ("q-bio.TO", "Tissues and Organs", "Quantitative Biology", "q-bio:q-bio:TO"),
    ("q-fin.CP", "Computational Finance", "Quantitative Finance", "q-fin:q-fin:CP"),
    ("q-fin.EC", "Economics", "Quantitative Finance", "q-fin:q-fin:EC"),
    ("q-fin.GN", "General Finance", "Quantitative Finance", "q-fin:q-fin:GN"),
    ("q-fin.MF", "Mathematical Finance", "Quantitative Finance", "q-fin:q-fin:MF"),
    ("q-fin.PM", "Portfolio Management", "Quantitative Finance", "q-fin:q-fin:PM"),
    ("q-fin.PR", "Pricing of Securities", "Quantitative Finance", "q-fin:q-fin:PR"),
    ("q-fin.RM", "Risk Management", "Quantitative Finance", "q-fin:q-fin:RM"),
    ("q-fin.ST", "Statistical Finance", "Quantitative Finance", "q-fin:q-fin:ST"),
    ("q-fin.TR", "Trading and Market Microstructure", "Quantitative Finance", "q-fin:q-fin:TR"),
    ("stat.AP", "Applications", "Statistics", "stat:stat:AP"),
    ("stat.CO", "Computation", "Statistics", "stat:stat:CO"),
    ("stat.ME", "Methodology", "Statistics", "stat:stat:ME"),
    ("stat.ML", "Machine Learning", "Statistics", "stat:stat:ML"),
    ("stat.OT", "Other Statistics", "Statistics", "stat:stat:OT"),
    ("stat.TH", "Statistics Theory", "Statistics", "stat:stat:TH"),
)


def _cats_for(group: str) -> tuple[str, ...]:
    return tuple(cat for cat, _, grp, _ in _SUBJECTS if grp == group)


MAJOR_DOMAINS: tuple[Domain, ...] = (
    Domain(
        key="ml",
        label="Machine Learning",
        description="cs.LG, cs.CL, cs.AI, stat.ML",
        group="Featured",
        oai_sets=("cs:cs:LG", "cs:cs:CL", "cs:cs:AI", "stat:stat:ML"),
        categories=("cs.LG", "cs.CL", "cs.AI", "stat.ML"),
        featured=True,
    ),
    Domain(
        key="cs",
        label="Computer Science",
        description="All 40 cs.* subjects",
        group="Featured",
        oai_sets=("cs",),
        categories=_cats_for("Computer Science"),
        featured=True,
    ),
    Domain(
        key="physics",
        label="Physics",
        description="Quantum, astro, cond-mat, hep, optics & more",
        group="Featured",
        oai_sets=("physics",),
        categories=_cats_for("Physics"),
        featured=True,
    ),
    Domain(
        key="math",
        label="Mathematics",
        description="All 32 math.* subjects",
        group="Featured",
        oai_sets=("math",),
        categories=_cats_for("Mathematics"),
        featured=True,
    ),
    Domain(
        key="q-bio",
        label="Quantitative Biology",
        description="All 10 q-bio.* subjects (genomics, neuro, biomol)",
        group="Featured",
        oai_sets=("q-bio",),
        categories=_cats_for("Quantitative Biology"),
        featured=True,
    ),
    Domain(
        key="stat",
        label="Statistics",
        description="All 6 stat.* subjects",
        group="Featured",
        oai_sets=("stat",),
        categories=_cats_for("Statistics"),
        featured=True,
    ),
    Domain(
        key="eess",
        label="Electrical Engineering & Systems",
        description="Audio, imaging, signal processing, control",
        group="Featured",
        oai_sets=("eess",),
        categories=_cats_for("Electrical Engineering & Systems"),
        featured=True,
    ),
    Domain(
        key="econ-fin",
        label="Economics & Finance",
        description="All econ.* and q-fin.* subjects",
        group="Featured",
        oai_sets=("econ", "q-fin"),
        categories=_cats_for("Economics") + _cats_for("Quantitative Finance"),
        featured=True,
    ),
)

SUBJECT_DOMAINS: tuple[Domain, ...] = tuple(
    Domain(
        key=code,
        label=f"{code} · {name}",
        description=group,
        group=group,
        oai_sets=(spec,),
        categories=(code,),
        featured=False,
    )
    for code, name, group, spec in _SUBJECTS
)

DOMAINS: tuple[Domain, ...] = MAJOR_DOMAINS + SUBJECT_DOMAINS
DOMAIN_BY_KEY: dict[str, Domain] = {d.key: d for d in DOMAINS}
DEFAULT_DOMAIN_KEYS: tuple[str, ...] = ("ml",)


def resolve_domains(keys: Sequence[str]) -> tuple[list[str], list[str], list[str], str]:
    """Validate and deduplicate domain keys into (keys, oai_sets, categories, name)."""
    ordered: list[Domain] = []
    seen: set[str] = set()
    for key in keys:
        if key not in DOMAIN_BY_KEY:
            raise ValueError(f"unknown domain: {key!r}")
        if key not in seen:
            seen.add(key)
            ordered.append(DOMAIN_BY_KEY[key])
    if not ordered:
        raise ValueError("at least one domain is required")

    domain_keys = [d.key for d in ordered]
    oai_sets = list(dict.fromkeys(s for d in ordered for s in d.oai_sets))
    categories = list(dict.fromkeys(c for d in ordered for c in d.categories))
    name = " + ".join(d.label for d in ordered)
    return domain_keys, oai_sets, categories, name
