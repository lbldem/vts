"""
Common.py -- event processing shared by all samples: corrections, object selection, event selection.

Called by Main.py (one condor job = a few NanoAOD files):
    out = process_file(path, is_data, kind, met_xy=...)

    is_data   True for data, False for MC
    kind      for data, the primary dataset: "EGamma", "MuonEG" or "Muon" (decides which triggers count,
              so that an event present in two datasets is taken only once). Not used for MC.
    met_xy    {"x": [intercept, slope], "y": [intercept, slope]} from MET_modulation.py, or None

Returned dict (Main.py pickles it; Make_Histograms.py reads it):
    out_vars        one entry per stored event: weight, n_jet, n_bjet, met_pt, met_phi, m_ll, lepton_channel,
                    is_os, n_pv, l0_*, l1_*, j0_*, j1_*; for MC also w_<correction>, s_<correction>_up/down,
                    LHEScaleWeight, PSWeight, LHEPdfWeight
    out_jets        one entry per selected jet of the stored events: pt, eta, phi, btag (and flavour for MC)
    variations      MC only. {"jesUp", "jesDown", "jerUp", "jerDown", "elScaleUp", "elScaleDown", "elSmearUp",
                    "elSmearDown"}: each has its own out_vars / out_jets, because shifting a jet or electron
                    energy changes which events pass the selection.
    cutflow         number of events after each cut
    cutflow_weight  sum of weights after each cut
    sumw            MC: sum of genWeight over all generated events (from the Runs tree); used for normalisation
    theory_sumw     MC: sums of genWeight x (scale / PS / PDF weight) over all events read

Stored events and cuts. Three cuts are counted in the cutflow but NOT applied to the stored events:
"Leptons opposite charge", the Z veto and "MET > 40". They are applied later (Make_Histograms.py), which
allows same-sign events and the Z window to be used as control regions.

Order of the steps in process_events:
    data only: golden JSON  ->  electron energy scale (data) or smearing (MC)  ->  JEC  ->  JER (MC)
    ->  type-1 MET recomputed from the corrected jets (+ electron change, + xy correction)
    ->  build(): object selection, scale factors, event selection, output arrays
    ->  MC: build() again for each shifted jet / electron energy
"""

import awkward as ak
import numpy as np
import uproot
import correctionlib
import json


# ---------------------------------------------------------------------------------------------------------
# Selection values
# ---------------------------------------------------------------------------------------------------------
LEP_ETA_MAX  = 2.4
MU_ISO_MAX   = 0.15
EL_GAP       = (1.4442, 1.566)       # |supercluster eta| between barrel and endcap: electrons there are rejected
MLL_MIN      = 20.0
Z_MASS, Z_WINDOW = 91.1876, 15.0
MET_MIN      = 40.0
JET_PT_MIN, JET_ETA_MAX, JET_LEP_DR_MIN   = 30.0, 2.4, 0.4
BTAG_WP      = 0.1272               # medium working point
T1_JET_PT_MIN, T1_JET_ETA_MAX, T1_JET_EMF_MAX = 15.0, 5.2, 0.9
JEC_ETA_MAX  = 5.19                 # |eta| up to which the JEC is evaluated at the muon-subtracted direction
EL_BARREL_SC = 1.479                 # |supercluster eta| below this = barrel; decides the dxy / dz limits
EL_BARREL_DZ_MAX, EL_BARREL_DXY_MAX = 0.10, 0.05
EL_ENDCAP_DZ_MAX, EL_ENDCAP_DXY_MAX = 0.20, 0.10
DEBUG = False

# ---------------------------------------------------------------------------------------------------------
# Triggers, MET filters, branches to read
# ---------------------------------------------------------------------------------------------------------
HLT_PATHS = {"ee":  ["HLT_Ele23_Ele12_CaloIdL_TrackIdL_IsoVL",
                    "HLT_DoubleEle25_CaloIdL_MW",
                    "HLT_Ele32_WPTight_Gsf"],

            "emu_cross": ["HLT_Mu23_TrkIsoVVL_Ele12_CaloIdL_TrackIdL_IsoVL",
                          "HLT_Mu8_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ",
                          "HLT_Mu12_TrkIsoVVL_Ele23_CaloIdL_TrackIdL_IsoVL_DZ"],

            "single_el": ["HLT_Ele32_WPTight_Gsf"],

            "single_mu": ["HLT_IsoMu24"],

            "mumu": ["HLT_Mu17_TrkIsoVVL_Mu8_TrkIsoVVL_DZ_Mass3p8",
                    "HLT_IsoMu24"]}

MET_FILTER_PATHS = ["Flag_goodVertices", "Flag_globalSuperTightHalo2016Filter", "Flag_EcalDeadCellTriggerPrimitiveFilter",
                    "Flag_BadPFMuonFilter", "Flag_BadPFMuonDzFilter", "Flag_hfNoisyHitsFilter", "Flag_eeBadScFilter",
                    "Flag_ecalBadCalibFilter"]

BASE_BRANCHES = ["Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_tightId", "Muon_pfRelIso04_all", "Muon_pdgId", "Muon_charge"
                "Electron_pt", "Electron_eta", "Electron_phi", "Electron_mass", "Electron_mvaIso_WP90", "Electron_charge", "Electron_superclusterEta", "Electron_pdgId", "Electron_dxy", "Electron_dz", "Electron_r9",
                "Jet_pt", "Jet_eta", "Jet_phi", "Jet_mass", "Jet_btagUParTAK4B", "Jet_nConstituents", "Jet_btagUParTAK4SvCB",
                "Jet_chMultiplicity", "Jet_neMultiplicity", "Jet_chHEF", "Jet_neHEF", "Jet_chEmEF", "Jet_neEmEF", "Jet_muEF", "Jet_rawFactor", "Jet_area", "Jet_muonSubtrFactor", "Jet_muonSubtrDeltaEta", "Jet_muonSubtrDeltaPhi",
                "Jet_nElectrons", "Jet_nMuons",
                "RawPuppiMET_pt", "RawPuppiMET_phi", "CorrT1METJet_rawPt", "CorrT1METJet_eta", "CorrT1METJet_phi", "CorrT1METJet_area", "CorrT1METJet_EmEF", "CorrT1METJet_muonSubtrFactor", "CorrT1METJet_muonSubtrDeltaEta", "CorrT1METJet_muonSubtrDeltaPhi",
                "Rho_fixedGridRhoFastjetAll", "event", "PV_npvsGood"]

MC_BRANCHES = ["Jet_genJetIdx", "genWeight", "Jet_hadronFlavour", "Pileup_nTrueInt", "GenPart_pdgId", "GenPart_pt", "GenPart_statusFlags", "GenJet_pt", "GenJet_eta", "GenJet_phi"]
DATA_BRANCHES = ["Electron_seedGain", "run", "luminosityBlock"]

THEORY_BRANCHES = ["LHEScaleWeight", "PSWeight", "LHEPdfWeight"]

ALL_HLT = sorted({p for paths in HLT_PATHS.values() for p in paths})


# ---------------------------------------------------------------------------------------------------------
# Correction files (correctionlib). Loaded once, when the module is imported.
# ---------------------------------------------------------------------------------------------------------
PU_CORR = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/LUM/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-04-15/puWeights_CDEFGHI.json.gz")["Collisions24_CDEFGHI_goldenJSON"]
MU_CORR_SET = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/MUO/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-06-18/muon_Z.json.gz")
MU_ID_CORR = MU_CORR_SET["NUM_TightID_DEN_TrackerMuons"]
MU_ISO_CORR = MU_CORR_SET["NUM_TightPFIso_DEN_TightID"]
EL_ID_CORR = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2025-12-15/electron.json.gz")["Electron-ID-SF"]
EL_CORR_SET = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/EGM/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2025-12-15/electronSS_EtDependent.json.gz")
EL_SMEAR_CORR = EL_CORR_SET["SmearAndSyst"]
EL_SCALE_CORR = EL_CORR_SET.compound["Scale"]
JET_ID_CORR = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/jetid.json.gz")["AK4PUPPI_TightLeptonVeto"]
JET_VETO_MAP = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/jetvetomaps.json.gz")["Summer24Prompt24_RunBCDEFGHI_V1"]
JET_JERC_CORR_SET = correctionlib.CorrectionSet.from_file("/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15/2026-07-16/jet_jerc.json.gz")
JEC_CORR_MC = JET_JERC_CORR_SET.compound["Summer24Prompt24_V5_MC_L1L2L3Res_AK4PFPuppi"]
JEC_CORR_DATA = JET_JERC_CORR_SET.compound["Summer24Prompt24_V5_DATA_L1L2L3Res_AK4PFPuppi"]
JER_RES = JET_JERC_CORR_SET["Summer24Prompt24_JRV2_MC_PtResolution_AK4PFPuppi"]
JER_SF = JET_JERC_CORR_SET["Summer24Prompt24_JRV2_MC_ScaleFactor_AK4PFPuppi"]
JER_SF_UNC = JET_JERC_CORR_SET["Summer24Prompt24_JRV2_MC_SFUncertainty_AK4PFPuppi"]
JES_UNC = JET_JERC_CORR_SET["Summer24Prompt24_V5_MC_Total_AK4PFPuppi"]

golden = json.load(open("/cvmfs/cms-griddata.cern.ch/cat/metadata/DC/Collisions24/latest/Cert_Collisions2024_378981_386951_Golden.json"))


# ---------------------------------------------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------------------------------------------
def collection(events, prefix, fields):
    """Branches <prefix>_<field> zipped into one array of records, e.g. collection(events, "Muon", ["pt"]).pt."""
    return ak.zip({f: events[f"{prefix}_{f}"] for f in fields})

def flat_x(x):
    """Per-event lists -> one flat numpy array (correction lib takes flat arrays). ak.unflatten(..., counts) undoes it."""
    return ak.to_numpy(ak.flatten(x))

def delta_phi(phi1, phi2):
    """phi1 - phi2, brought into (-pi, pi]."""
    dphi = phi1 - phi2
    return np.arctan2(np.sin(dphi), np.cos(dphi))

def delta_r(eta1, eta2, phi1, phi2):
    return np.sqrt((eta1 - eta2)**2 + delta_phi(phi1, phi2)**2)

def four_vector(obj, mass=0.0):
    """(E, px, py, pz) from pt, eta, phi and mass."""
    px = obj.pt * np.cos(obj.phi)
    py = obj.pt * np.sin(obj.phi)
    pz = obj.pt * np.sinh(obj.eta)
    E = np.sqrt(np.maximum(px**2 + py**2 + pz**2 + mass**2, 0.0))
    return E, px, py, pz

def pair_mass(a, b, mass_a=0.0, mass_b=0.0):
    """Invariant mass of a + b."""
    Ea, pxa, pya, pza = four_vector(a, mass_a)
    Eb, pxb, pyb, pzb = four_vector(b, mass_b)
    return np.sqrt(np.maximum((Ea + Eb)**2 - (pxa + pxb)**2 - (pya + pyb)**2 - (pza + pzb)**2, 0.0))

def hlt_cut(events):
    """{group name in HLT_PATHS: event mask, True if any path of the group fired}."""
    trig = {}
    for channel, paths in HLT_PATHS.items():
        m = np.zeros(len(events), dtype=bool)
        for p in paths:
            m = m | ak.to_numpy(events[p])
        trig[channel] = m
    return trig

def lumi_mask(run, lumi, golden):
    """True for events whose (run, luminosity block) is listed in the goldenJSON."""
    ok = np.zeros(len(run), dtype=bool)
    for r in np.unique(run):
        in_run = run == r
        in_range = np.zeros(len(run), dtype=bool)
        for lo, hi in golden.get(str(r), []):
            in_range = in_range | ((lumi >= lo) & (lumi <= hi))
        ok = ok | (in_run & in_range)
    return ok

def met_filter_combine(events):
    """True for events that pass every flag in MET_FILTER_PATHS."""
    m = np.ones(len(events), dtype=bool)
    for flag in MET_FILTER_PATHS:
        m = m & events[flag]
    return m

def total_weight(weights):
    """Product of all entries of the dict: one weight per event."""
    total = 1.0
    for value in weights.values():
        total = value * total
    return total

def event_product(sf_flat, counts):
    """Per-object scale factors -> per-event product (an event without objects gets 1)."""
    return ak.to_numpy(ak.prod(ak.unflatten(sf_flat, counts), axis=1))

def object_sf(corr, counts, *inputs):
    """Evaluate a per-object scale factor and multiply it over the objects of each event."""
    sf_flat = corr.evaluate(*inputs)
    sf_result = event_product(sf_flat, counts)
    return sf_result

def top_pt_reweight(pt):
    """Top pT reweighting function (ratio of the NNLO QCD + NLO EW prediction to POWHEG + PYTHIA), per top quark."""
    return 0.103 * np.exp(-0.0118 * pt) - 0.000134 * pt + 0.973

def jec_factor(corr, area, eta, raw_pt, phi, rho):
    """JEC factor per jet for MC; corrected pT = raw pT * factor."""
    rho_jet, _ = ak.broadcast_arrays(rho, raw_pt)
    jec_flat = corr.evaluate(flat_x(area), flat_x(eta), flat_x(raw_pt), flat_x(rho_jet), flat_x(phi))
    return ak.unflatten(jec_flat, ak.num(raw_pt, axis=1))

def jec_factor_data(corr, area, eta, raw_pt, phi, rho, run):
    """JEC factor per jet for data; same as jec_factor, with the run number as one more input."""
    rho_jet, _ = ak.broadcast_arrays(rho, raw_pt)
    run_flat, _ = ak.broadcast_arrays(run, raw_pt)
    jec_flat = corr.evaluate(flat_x(area), flat_x(eta), flat_x(raw_pt), flat_x(rho_jet), flat_x(phi), flat_x(run_flat).astype(float))
    return ak.unflatten(jec_flat, ak.num(raw_pt, axis=1))

def jet_without_muons(raw_pt, obj):
    """
    Raw pT, eta and phi of a jet after its muons are removed (the input of the JEC used for the type-1 MET).
    NanoAOD stores: muonSubtrFactor = 1 - (raw pT without muons) / (raw pT),
                    muonSubtrDeltaEta / DeltaPhi = (eta / phi without muons) - (eta / phi of the jet).
    If the shifted eta leaves the range covered by the JEC file, the eta of the jet is used instead.
    """
    pt = raw_pt * (1.0 - obj.muonSubtrFactor)
    eta = obj.eta + obj.muonSubtrDeltaEta
    eta = ak.where(abs(eta) < JEC_ETA_MAX, eta, obj.eta)
    phi = delta_phi(obj.phi + obj.muonSubtrDeltaPhi, 0.0)
    return pt, eta, phi

def close_jet_veto(jet, lepton, dr_min=JET_LEP_DR_MIN):
    """Per jet: True if the jet is farther than dr_min from every selected lepton."""
    pairs = ak.cartesian({"jet": jet, "lepton": lepton}, axis=1, nested=True)
    dr = delta_r(pairs.jet.eta, pairs.lepton.eta, pairs.jet.phi, pairs.lepton.phi)
    return ak.all(dr > dr_min, axis=2)


# ---------------------------------------------------------------------------------------------------------
# Event selection
# ---------------------------------------------------------------------------------------------------------
def select_events(lepton, trig, met, n_jet, n_bjet, weight, met_filter, jet_veto_map_ok, is_data, kind):
    """
    Dilepton event selection and cutflow.
    
    Returns (keep, cutflow, cutflow_weight, lepton, inv_mass, os_ok)
        keep        mask of the events to store. It contains every cut except the three in "skip"
                (opposite charge, Z veto, MET > 40) and the b-jet cut.
        cutflow / cutflow weight    
                    counts and weight sums after each cut, all cuts applied one after another
        lepton      selected leptons sorted by pT and padded to two entries
        inv_mass    m_ll of the two leading leptons
        os_ok       True if the two leptons have opposite charge
    
    Triggers. MC: any trigger of the event's channel. Data: each event is accepted from one dataset only:
        ee          EGamma, ee triggers
        emu         MuonEG if a cross trigger fired; otherwise Muon if the single-muon trigger fired;
                    otherwise EGamma if the single-electron trigger fired
        mumu        Muon, mumu triggers

    """
    met_filter_ok = met_filter
    pair_ok = ak.num(lepton, axis=1) == 2
    lepton = lepton[ak.argsort(lepton.pt, axis=1, ascending=False)]
    lepton = ak.pad_none(lepton, 2, axis=1)
    l0 = lepton[:, 0]; l1 = lepton[:, 1]

    n_el = ak.fill_none((abs(l0.pdgId) == 11), False) * 1 + ak.fill_none((abs(l1.pdgId) == 11), False) * 1
    is_ee, is_emu, is_mumu = (n_el == 2), (n_el == 1), (n_el == 0)

    if is_data:
        if kind == "EGamma":
            hlt_ok = (is_ee & trig["ee"]) | (is_emu & trig["single_el"] & ~trig["emu_cross"] & ~trig["single_mu"])
        elif kind == "MuonEG":
            hlt_ok = is_emu & trig["emu_cross"]
        else:
            hlt_ok = (is_mumu & trig["mumu"]) | (is_emu & trig["single_mu"] & ~trig["emu_cross"])
    else:
        hlt_ok = (is_ee & trig["ee"]) | (is_emu & (trig["emu_cross"] | trig["single_mu"] | trig["single_el"])) | (is_mumu & trig["mumu"])
    
    os_ok = ak.fill_none(l0.pdgId * l1.pdgId < 0, False)
    inv_mass = pair_mass(l0, l1, l0.mass, l1.mass)
    mll_ok = ak.fill_none(inv_mass > MLL_MIN, False)
    same_flav = ak.fill_none(abs(l0.pdgId) == abs(l1.pdgId), False)
    in_z = same_flav & ak.fill_none(abs(inv_mass - Z_MASS) < Z_WINDOW, False)
    zveto_ok = ~in_z
    zcut_name = "|m_ll - m_Z| < 15 veto"
    met_ok = ~same_flav | ak.fill_none(met.pt > MET_MIN, False)
    jet_ok = ak.fill_none(n_jet >= 2, False)
    bjet_ok = ak.fill_none(n_bjet <= 1, False)

    cutflow, cutflow_weight, left, keep = {}, {}, ak.ones_like(pair_ok, dtype=bool), ak.ones_like(pair_ok, dtype=bool)
    cutflow["all"], cutflow_weight["all"] = len(weight), float(ak.sum(weight))
    skip = [zcut_name, "Leptons opposite charge", "MET > 40"]
    for name, m in [("MET Filter", met_filter_ok), ("Has 2 leptons", pair_ok), ("HLT", hlt_ok), ("Leptons opposite charge", os_ok),
                    ("m_ll > 20", mll_ok), (zcut_name, zveto_ok), ("MET > 40", met_ok), ("Jet veto map", jet_veto_map_ok), ("Has 2 jets", jet_ok)]:
        left = left & m
        keep = keep & m if name not in skip else keep
        cutflow_weight[name] = float(ak.sum(weight[left]))
        cutflow[name] = int(ak.sum(left))
    final = left & bjet_ok
    cutflow["Has <=1 b-jet"] = int(ak.sum(final))
    cutflow_weight["Has <=1 b-jet"] = float(ak.sum(weight[final]))
    return keep, cutflow, cutflow_weight, lepton, inv_mass, os_ok


# ---------------------------------------------------------------------------------------------------------
# One chunk of events
# ---------------------------------------------------------------------------------------------------------
def process_events(events, is_data, kind, met_xy=None, do_alt=False):
    """Corrections, selection and output arrays for one chunk of events. See the top of the file for the output."""

    # --- Objects ---
    if is_data:
        lumi_ok = lumi_mask(ak.to_numpy(events["run"]), ak.to_numpy(events["luminosityBlock"]), golden)
        events = events[lumi_ok]
    
    muon = collection(events, "Muon", ["pt", "eta", "phi", "mass", "charge", "tightId", "pfRelIso04_all", "pdgId"])
    if is_data:
        electron = collection(events, "Electron", ["pt", "eta", "phi", "mass", "charge", "mvaIso_WP90", "superclusterEta", "pdgId", "dxy", "dz", "r9", "seedGain"])
        jet = collection(events, "Jet", ["pt", "eta", "phi", "mass", "btagUParTAK4B", "chMultiplicity", "neMultiplicity", "chHEF", "neHEF", "chEmEF", "neEmEF", "muEF", 
                                         "rawFactor", "area", "muonSubtrFactor", "muonSubtrDeltaEta", "muonSubtrDeltaPhi", "nMuons", "nElectrons", "btagUParTAK4SvCB"])
    else:
        electron = collection(events, "Electron", ["pt", "eta", "phi", "mass", "charge", "mvaIso_WP90", "superclusterEta", "pdgId", "dxy", "dz", "r9"])
        jet = collection(events, "Jet", ["pt", "eta", "phi", "mass", "btagUParTAK4B", "chMultiplicity", "neMultiplicity", "chHEF", "neHEF", "chEmEF", "neEmEF", "muEF", 
                                         "rawFactor", "area", "genJetIdx", "hadronFlavour", "muonSubtrFactor", "muonSubtrDeltaEta", "muonSubtrDeltaPhi", "nMuons", "nElectrons", "btagUParTAK4SvCB"])
    lepton_mutual_fields = ["pt", "eta", "phi", "mass", "pdgId", "charge"]
    muon_sel = collection(events, "Muon", lepton_mutual_fields)
    electron_sel = collection(events, "Electron", lepton_mutual_fields)
    corrt1metjet = collection(events, "CorrT1METJet", ["rawPt", "eta", "phi", "area", "EmEF", "muonSubtrFactor", "muonSubtrDeltaEta", "muonSubtrDeltaPhi"])
    if not is_data:
        gen = collection(events, "GenPart", ["pt", "pdgId", "statusFlags"])
        genjet = collection(events, "GenJet", ["pt", "eta", "phi"])

    # --- Electron energy: scale correction (data) or smearing (MC) ---
    if is_data:
        electron_run, _ = ak.broadcast_arrays(events["run"], electron.pt)
        electron_counts = ak.num(electron.pt, axis=1)
        c_eesc = ak.unflatten(EL_SCALE_CORR.evaluate("scale", flat_x(electron_run).astype(float), flat_x(electron.superclusterEta), flat_x(electron.r9), flat_x(electron.pt), flat_x(electron.seedGain).astype(float)), electron_counts)
        electron["pt_before_eesc"] = electron.pt
        electron["pt"] = c_eesc * electron.pt
        electron_sel["pt"] = c_eesc * electron_sel.pt
    else:
        # one random number per chunk, seeded with the first event number: the same input gives the same output
        electron_counts = ak.num(electron.pt, axis=1)
        ees_sig = ak.unflatten(EL_SMEAR_CORR.evaluate("smear", flat_x(electron.pt), flat_x(electron.r9), flat_x(electron.superclusterEta)), electron_counts)
        rng = np.random.default_rng(int(events["event"][0]) if len(events) > 0 else 0)
        gauss_ees = ak.unflatten(rng.normal(0.0, 1.0, ak.sum(electron_counts)), electron_counts)
        c_ees = 1.0 + gauss_ees * ees_sig
        electron["pt_before_ees"] = electron.pt
        electron["pt"] = c_ees * electron.pt 
        electron['mass'] = c_ees * electron.mass
        electron_sel["pt_before_ees"] = electron_sel.pt
        electron_sel["pt"] = c_ees * electron_sel.pt
        electron_sel["mass"] = c_ees * electron_sel.mass

    # --- JEC: NanoAOD pT -> raw pT -> pT with the JEC version chosen above ---
    if is_data:
        rho = events["Rho_fixedGridRhoFastjetAll"]
        run = events["run"]
        jet_raw_pt = jet.pt * (1.0 - jet.rawFactor)
        jec = jec_factor_data(JEC_CORR_DATA, jet.area, jet.eta, jet_raw_pt, jet.phi, rho, run)
        jet["pt"] = jet_raw_pt * jec
        jet["mass"] = jet.mass * (1.0 - jet.rawFactor) * jec
    else:
        rho = events["Rho_fixedGridRhoFastjetAll"]
        jet_raw_pt = jet.pt * (1.0 - jet.rawFactor)
        jec = jec_factor(JEC_CORR_MC, jet.area, jet.eta, jet_raw_pt, jet.phi, rho)
        jet["pt"] = jet_raw_pt * jec
        jet["mass"] = jet.mass * (1.0 - jet.rawFactor) * jec
    
    jet_pt_after_jec = jet.pt     # pT after JEC, before JER

    # JEC for the type-1 MET: the muons are removed from the raw jet first, then the JEC is evaluated on what is left
    jet_nomu_raw_pt, jet_nomu_eta, jet_nomu_phi = jet_without_muons(jet_raw_pt, jet)
    if is_data:
        jet_nomu_jec_pt = jet_nomu_raw_pt * jec_factor_data(JEC_CORR_DATA, jet.area, jet_nomu_eta, jet_nomu_raw_pt, jet_nomu_phi, rho, run)
    else:
        jet_nomu_jec_pt = jet_nomu_raw_pt * jec_factor(JEC_CORR_MC, jet.area, jet_nomu_eta, jet_nomu_raw_pt, jet_nomu_phi, rho)
    

    jet_counts = ak.num(jet.pt, axis=1)
    if not is_data:
        # --- JER (MC only) ---
        # jet matched to a generator jet: reco - gen pT difference scaled by the JER scale factor
        # unmatched et: random smearing, width = resolution * sqrt(SF^2 - 1)
        jet_rho, _ = ak.broadcast_arrays(rho, jet.pt)
        jer_res = ak.unflatten(JER_RES.evaluate(flat_x(jet.eta), flat_x(jet.pt), flat_x(jet_rho)), jet_counts)
        jer_sf = ak.unflatten(JER_SF.evaluate(flat_x(jet.eta), flat_x(jet.pt)), jet_counts)
        has_gen = (jet.genJetIdx >= 0) & (jet.genJetIdx < ak.num(genjet, axis=1))
        matched_genjet = ak.pad_none(genjet, 1, axis=1)[ak.where(has_gen, jet.genJetIdx, 0)]
        jet_gen_match = ak.fill_none((has_gen & (delta_r(jet.eta, matched_genjet.eta, jet.phi, matched_genjet.phi) < 0.2)
                                    & (abs(jet.pt - matched_genjet.pt) < 3.0 * jer_res * jet.pt)), False)
        gauss_jer = ak.unflatten(rng.normal(0.0, 1.0, ak.sum(jet_counts)), jet_counts)
        def jer_factor(sf):
            c_match = ak.fill_none(1 + (sf - 1)*((jet_pt_after_jec - matched_genjet.pt) / jet_pt_after_jec), 1.0)
            c_unmatch = 1.0 + gauss_jer * jer_res * np.sqrt(np.maximum(sf**2 - 1.0, 0.0))
            return np.maximum(ak.where(jet_gen_match, c_match, c_unmatch), 0.0)
        c_jer = jer_factor(jer_sf)
        jet["pt"] = c_jer * jet.pt
        jet["mass_before_jer"] = jet.mass
        jet["mass"] = c_jer * jet.mass

    
    # --- Type-1 MET ---
    # CorrT1METJet = the low-pT jets that are not in the Jet collection; they get the same JEC and JER smearing.
    # JEC for CorrT1METJets, without muons

    corrt1_nomu_raw_pt, corrt1_nomu_eta, corrt1_nomu_phi = jet_without_muons(corrt1metjet.rawPt, corrt1metjet)
    if is_data:
        corrt1_nomu_jec_pt = corrt1_nomu_raw_pt * jec_factor_data(JEC_CORR_DATA, corrt1metjet.area, corrt1_nomu_eta, corrt1_nomu_raw_pt, corrt1_nomu_phi, rho, run)
    else:
        corrt1_nomu_jec_pt = corrt1_nomu_raw_pt * jec_factor(JEC_CORR_MC, corrt1metjet.area, corrt1_nomu_eta, corrt1_nomu_raw_pt, corrt1_nomu_phi, rho)
    


    # JER for CorrT1METJets, without muons
    if not is_data:
        corrt1_nomu_rho, _ = ak.broadcast_arrays(rho, corrt1_nomu_jec_pt)
        corrt1_nomu_counts = ak.num(corrt1_nomu_jec_pt, axis=1)
        corrt1_nomu_jer_res = ak.unflatten(JER_RES.evaluate(flat_x(corrt1_nomu_eta), flat_x(corrt1_nomu_jec_pt), flat_x(corrt1_nomu_rho)), corrt1_nomu_counts)
        corrt1_nomu_jer_sf = ak.unflatten(JER_SF.evaluate(flat_x(corrt1_nomu_eta), flat_x(corrt1_nomu_jec_pt)), corrt1_nomu_counts)
        c_gauss_jer = ak.unflatten(rng.normal(0.0, 1.0, ak.sum(corrt1_nomu_counts)), corrt1_nomu_counts)
        def corrt1_jer_factor(sf):
            return 1.0 + c_gauss_jer * corrt1_nomu_jer_res * np.sqrt(np.maximum(sf**2 - 1.0, 0.0))
        corrt1metjet["pt"] = corrt1_jer_factor(corrt1_nomu_jer_sf) * corrt1_nomu_jec_pt
    else:
        corrt1metjet["pt"] = corrt1_nomu_jec_pt
    
    rawpuppimet_pt = events["RawPuppiMET_pt"]
    rawpuppimet_phi = events["RawPuppiMET_phi"]
    el_pt_old = electron["pt_before_eesc"] if is_data else electron["pt_before_ees"]

    def compute_met(jet_pt, corrt1_nomu_pt, el_pt):
        """
        MET recomputed from RawPuppiMET for the given jet, CorrT1METJet and electron pT.
            1. Jets enter without their muons. pT without muons after all corrections = (JEC pT without muons) * (jet_pt / pT of the jet after JEC).
               The second factor carries whatever was done to the jet after the JEC: the JER factor and, for the variated cases, the JES or JER variation.
               CorrT1METJet does not require this ratio.
            2. For each jet with that pT > 15GeV, |eta| < 5.2 and EM fraction < 0.9:
               (that pT) - (raw pT without muons), along the direction of the jet without muons.
               (The JME recipe subtracts the pT after the L1 correction; for PUPPI jets L1 is 1, so that is the raw pT.)
               The sum of these vectors is subtracted from RawPupiMET.
            3. The change of the electron pT (after - before the scale / smearing corrections) is subtracted too.
            4. If met_xy is given: the fitted <MET_x>, <MET_y> as a function of the number of good vertices is subtracted.
        The pT arguments allow the same function to be used for the nominal MET and for every variated one.
        """

        jet_nomu_pt = jet_nomu_jec_pt * (jet_pt / jet_pt_after_jec)
        jet_phi = jet_nomu_phi 
        corrt1_phi = corrt1_nomu_phi
        jet_dpt = ak.where((jet_nomu_pt > T1_JET_PT_MIN) & (abs(jet.eta) < T1_JET_ETA_MAX) & ((jet.chEmEF + jet.neEmEF) < T1_JET_EMF_MAX), jet_nomu_pt - jet_nomu_raw_pt, 0.0)
        corrt1_dpt = ak.where((corrt1_nomu_pt > T1_JET_PT_MIN) & (abs(corrt1metjet.eta) < T1_JET_ETA_MAX) & (corrt1metjet.EmEF < T1_JET_EMF_MAX), corrt1_nomu_pt - corrt1_nomu_raw_pt, 0.0)
        el_dpt = el_pt - el_pt_old
        dx = ak.sum(jet_dpt * np.cos(jet_phi), axis=1) + ak.sum(corrt1_dpt * np.cos(corrt1_phi), axis=1) + ak.sum(el_dpt * np.cos(electron.phi), axis=1)
        dy = ak.sum(jet_dpt * np.sin(jet_phi), axis=1) + ak.sum(corrt1_dpt * np.sin(corrt1_phi), axis=1) + ak.sum(el_dpt * np.sin(electron.phi), axis=1)
        x = rawpuppimet_pt * np.cos(rawpuppimet_phi) - dx
        y = rawpuppimet_pt * np.sin(rawpuppimet_phi) - dy

        if met_xy is not None:
            npv = events["PV_npvsGood"]
            x = x - (met_xy["x"][0] + met_xy["x"][1] * npv)
            y = y - (met_xy["y"][0] + met_xy["y"][1] * npv)
        
        return ak.zip({"pt": np.hypot(x, y), "phi": np.arctan2(y, x)})
    met = compute_met(jet.pt, corrt1metjet.pt, electron.pt)


    # --- Generator weights (scale, parton shower, PDF) and their sums over all events of the chunk ---
    theory_arr, theory_sumw = {}, {}
    if not is_data and len(events) > 0:
        gen_w = ak.to_numpy(ak.values_astype(events["genWeight"], np.float64))
        theory_sumw["nominal"] = np.array([gen_w.sum()])
        for name in THEORY_BRANCHES:
            if name in events.fields:
                arr = ak.to_numpy(events[name]).astype(np.float32)
                theory_arr[name] = arr
                theory_sumw[name] = (gen_w[:, None] * arr).sum(axis=0)
    

    # --- Trigger and MET filter decisions ---
    trig = hlt_cut(events)
    met_filter = met_filter_combine(events)

    def build(jet, met, electron, electron_sel, muon_sel, full):
        """
        Object selection, scale factors, event selection and output arrays for one set of jet / MET / electron energies,
        called once with the nominal energies (full = True) and once per shifted energy (full = False; then the per-event weights and theory weights are not stored again).
        """

        # --- Object selection ---
        good_muon = ((muon.pt > 25.0)
                    & (abs(muon.eta) < LEP_ETA_MAX)
                    & (muon.tightId)
                    & (muon.pfRelIso04_all < MU_ISO_MAX))
        good_electron = ((electron.pt > 25.0)
                        & (abs(electron.eta) < LEP_ETA_MAX)
                        & (electron.mvaIso_WP90)
                        & ((abs(electron.superclusterEta) > EL_GAP[1]) | (abs(electron.superclusterEta) < EL_GAP[0])))
        el_barrel = abs(electron.superclusterEta) <= EL_BARREL_SC
        el_ip_sel = ak.where(el_barrel,
                            (abs(electron.dz) <= EL_BARREL_DZ_MAX) & (abs(electron.dxy) <= EL_BARREL_DXY_MAX),
                            (abs(electron.dz) <= EL_ENDCAP_DZ_MAX) & (abs(electron.dxy) <= EL_ENDCAP_DXY_MAX))
        good_electron = good_electron & el_ip_sel
        electron = electron[good_electron]
        electron_sel = electron_sel[good_electron]
        muon_sel = muon_sel[good_muon]
        lepton_sel = ak.concatenate([electron_sel, muon_sel], axis=1)
        jet_kin = ((jet.pt > JET_PT_MIN)
                    & (abs(jet.eta) < JET_ETA_MAX))
        jet_clean = close_jet_veto(jet, lepton_sel, JET_LEP_DR_MIN)
        jet_kin_b = jet_kin & (jet.btagUParTAK4B > BTAG_WP)


        # Jet ID correction (tight, lepton veto), evaluated from the jet constituents using correctionlib
        jet_id_corr_variables = [flat_x(jet[v]) for v in ["eta", "chHEF", "neHEF", "chEmEF", "neEmEF", "muEF"]]
        flat_jet_chMultiplicity = flat_x(jet.chMultiplicity).astype(int)
        flat_jet_neMultiplicity = flat_x(jet.neMultiplicity).astype(int)
        jet_id = ak.unflatten(JET_ID_CORR.evaluate(*jet_id_corr_variables, flat_jet_chMultiplicity, flat_jet_neMultiplicity, flat_jet_chMultiplicity + flat_jet_neMultiplicity), jet_counts) > 0.5

        # Jet veto map: the event is rejected if any jet (pT > 15, jet ID, EM fraction < 0.9) points to a vetoed region
        jet_in_veto_map = ak.unflatten(JET_VETO_MAP.evaluate("jetvetomap", flat_x(jet.eta), flat_x(jet.phi)), jet_counts) > 0
        jet_for_veto_map = (jet.pt > 15) & (jet_id) & ((jet.chEmEF + jet.neEmEF) < 0.9)
        jet_veto_map_ok = ~ak.any(jet_in_veto_map & jet_for_veto_map, axis=1)
        good_jet = jet_kin & jet_clean & jet_id
        good_bjet = jet_kin_b & jet_clean & jet_id
        n_jet = ak.sum(good_jet, axis=1)
        n_bjet = ak.sum(good_bjet, axis=1)
        jet_sel = jet[good_jet]
        jet_sel = jet_sel[ak.argsort(jet_sel.pt, axis=1, ascending=False)]


        weights = {}
        systematic = {}
        if not is_data:
            # --- Scale factors (MC). weights = nominal, systematic = shifted by one standard deviation ---
            weights["gen"] = ak.values_astype(events["genWeight"], np.float64)

            # Pileup reweighting
            weights["pileup"] = PU_CORR.evaluate(ak.to_numpy(events["Pileup_nTrueInt"]), "nominal")
            systematic["pileup_up"] = PU_CORR.evaluate(ak.to_numpy(events["Pileup_nTrueInt"]), "up")
            systematic["pileup_down"] = PU_CORR.evaluate(ak.to_numpy(events["Pileup_nTrueInt"]), "down")

            # Muon ID and isolation
            flat_muon_eta = flat_x(muon_sel.eta)
            flat_muon_pt = flat_x(muon_sel.pt)
            weights["muon_id"] = object_sf(MU_ID_CORR, ak.num(muon_sel, axis=1), flat_muon_eta, flat_muon_pt, "nominal")
            systematic["muon_id_up"] = object_sf(MU_ID_CORR, ak.num(muon_sel, axis=1), flat_muon_eta, flat_muon_pt, "systup")
            systematic["muon_id_down"] = object_sf(MU_ID_CORR, ak.num(muon_sel, axis=1), flat_muon_eta, flat_muon_pt, "systdown")
            weights["muon_iso"] = object_sf(MU_ISO_CORR, ak.num(muon_sel, axis=1), flat_muon_eta, flat_muon_pt, "nominal")
            systematic["muon_iso_up"] = object_sf(MU_ISO_CORR, ak.num(muon_sel, axis=1), flat_muon_eta, flat_muon_pt, "systup")
            systematic["muon_iso_down"] = object_sf(MU_ISO_CORR, ak.num(muon_sel, axis=1), flat_muon_eta, flat_muon_pt, "systdown")

            # Electron ID and reconstruction (reconstruction SF comes in two pT ranges)
            electron_counts = ak.num(electron, axis=1)
            flat_electron_sceta = flat_x(electron.superclusterEta)
            flat_electron_pt = flat_x(electron.pt)
            weights["electron_id"] = object_sf(EL_ID_CORR, electron_counts, "2024Prompt", "sf", "wp90iso", flat_electron_sceta, flat_electron_pt)
            systematic["electron_id_up"] = object_sf(EL_ID_CORR, electron_counts, "2024Prompt", "sfup", "wp90iso", flat_electron_sceta, flat_electron_pt)
            systematic["electron_id_down"] = object_sf(EL_ID_CORR, electron_counts, "2024Prompt", "sfdown", "wp90iso", flat_electron_sceta, flat_electron_pt)

            elec_reco20to75 = EL_ID_CORR.evaluate("2024Prompt", "sf", "Reco20to75", flat_electron_sceta, np.clip(flat_electron_pt, None, 74.999999))
            elec_recoabove75 = EL_ID_CORR.evaluate("2024Prompt", "sf", "RecoAbove75", flat_electron_sceta, np.clip(flat_electron_pt, 75, None))            
            weights["electron_reco"] = ak.to_numpy(ak.prod(ak.unflatten(np.where(flat_electron_pt < 75.0, elec_reco20to75, elec_recoabove75), electron_counts), axis=1))
            elec_reco20to75_up = EL_ID_CORR.evaluate("2024Prompt", "sfup", "Reco20to75", flat_electron_sceta, np.clip(flat_electron_pt, None, 74.999999))
            elec_recoAbove75_up = EL_ID_CORR.evaluate("2024Prompt", "sfup", "RecoAbove75", flat_electron_sceta, np.clip(flat_electron_pt, 75, None))
            elec_reco20to75_down = EL_ID_CORR.evaluate("2024Prompt", "sfdown", "Reco20to75", flat_electron_sceta, np.clip(flat_electron_pt, None, 74.999999))
            elec_recoAbove75_down = EL_ID_CORR.evaluate("2024Prompt", "sfdown", "RecoAbove75", flat_electron_sceta, np.clip(flat_electron_pt, 75, None))
            systematic["electron_reco_up"] = ak.to_numpy(ak.prod(ak.unflatten(np.where(flat_electron_pt < 75.0, elec_reco20to75_up, elec_recoAbove75_up), electron_counts), axis=1))
            systematic["electron_reco_down"] = ak.to_numpy(ak.prod(ak.unflatten(np.where(flat_electron_pt < 75.0, elec_reco20to75_down, elec_recoAbove75_down), electron_counts), axis=1))

            # Top pT reweighting: sqrt(f(top pT) * f(antitop pT)); 1 for events without a top-antitop pair.
            # Applied to every sample that has both; whether it should be for ttZ etc. is still to be checked.
            last_copy = (gen.statusFlags & (1 << 13)) != 0
            top_pt = ak.firsts(gen.pt[(gen.pdgId == 6) & last_copy])
            antitop_pt = ak.firsts(gen.pt[(gen.pdgId == -6) & last_copy])
            weights["top_pt"] = ak.to_numpy(ak.fill_none(np.sqrt(top_pt_reweight(top_pt) * top_pt_reweight(antitop_pt)), 1.0))

        if is_data:
            weight = np.ones(len(events))
        else:
            weight = total_weight(weights)

        
        # --- Event selection and output arrays ---
        left, cutflow, cutflow_weight, lepton, inv_mass, os_ok = select_events(lepton_sel, trig, met, n_jet, n_bjet, weight, met_filter, jet_veto_map_ok, is_data, kind)
        left_np = ak.to_numpy(left)
        lepton_left = lepton[left]
        jet_left = jet_sel[left]

        def to_np(x):
            out = ak.to_numpy(ak.drop_none(x))
            assert len(out) == int(ak.sum(left)), "Passed events != Numpy array length"
            return out
        
        l0, l1 = lepton_left[:, 0], lepton_left[:, 1]
        lepton_channel = abs(l0.pdgId) + abs(l1.pdgId)

        out_vars = {
            "weight": to_np(weight[left]),
            "n_jet": to_np(n_jet[left]).astype(np.int8),
            "n_bjet": to_np(n_bjet[left]).astype(np.int8),
            "met_pt": to_np(met.pt[left]),
            "met_phi": to_np(met.phi[left]),
            "met_px": to_np(met.pt[left] * np.cos(met.phi[left])),
            "met_py": to_np(met.pt[left] * np.sin(met.phi[left])),
            "muon_flag": to_np(muon_sel.tightId[left]),
            "m_ll": to_np(inv_mass[left]),
            "lepton_channel": to_np(lepton_channel).astype(np.int8),
            "is_os": to_np(os_ok[left]),
            "n_pv": to_np(events["PV_npvsGood"][left]).astype(np.int16)}
        
        for name, obj in [("l0", l0), ("l1", l1)]:
            for var in ["pt", "eta", "phi", "mass", "charge"]: 
                out_vars[f"{name}_{var}"] = to_np(obj[var])
            out_vars[f"{name}_pdgId"] = to_np(obj["pdgId"]).astype(np.int8)
        
        if full:
            for name, arr in theory_arr.items():
                out_vars[name] = arr[left_np]
            for name, w in weights.items():
                out_vars[f"w_{name}"] = to_np(ak.Array(w)[left])
            for name, s in systematic.items():
                out_vars[f"s_{name}"] = to_np(ak.Array(s)[left])
        
        if is_data:
            for name in ["run", "luminosityBlock", "event"]:
                out_vars[name] = to_np(events[name][left])
        
        out_jets = {
            "pt": flat_x(jet_left.pt), 
            "eta": flat_x(jet_left.eta),
            "phi": flat_x(jet_left.phi),
            "mass": flat_x(jet_left.mass),
            "btag": flat_x(jet_left.btagUParTAK4B),
            "nElectrons": flat_x(jet_left.nElectrons),
            "nMuons": flat_x(jet_left.nMuons),
            "stag": flat_x(jet_left.btagUParTAK4SvCB)}

        if not is_data:
            out_jets["flavour"] = flat_x(jet_left.hadronFlavour)
        
        return cutflow, cutflow_weight, out_vars, out_jets
    
    cutflow, cutflow_weight, out_vars, out_jets = build(jet, met, electron, electron_sel, muon_sel, True)


    # --- MC: the selection repeated with shifted energies ---
    variations = {}
    if not is_data and not do_alt:
        # JES: jet pT and mass * (1 +- uncertainty); MET recomputed
        jes_u = ak.unflatten(JES_UNC.evaluate(flat_x(jet.eta), flat_x(jet.pt)), jet_counts)
        corrt1_u = ak.unflatten(JES_UNC.evaluate(flat_x(corrt1metjet.eta), flat_x(corrt1metjet.pt)), corrt1_nomu_counts)
        for vname, sign in [("jesUp", 1.0), ("jesDown", -1.0)]:
            jet_var = ak.with_field(jet, jet.pt * (1.0 + sign * jes_u), "pt")
            jet_var = ak.with_field(jet_var, jet_var.mass * (1.0 + sign * jes_u), "mass")
            met_var = compute_met(jet_var["pt"], corrt1metjet.pt * (1.0 + sign * corrt1_u), electron.pt)
            _, _, v_vars, v_jets = build(jet_var, met_var, electron, electron_sel, muon_sel, False)
            variations[vname] = {"out_vars": v_vars, "out_jets": v_jets}

        # JER: the JER step repeated with scale factor * (1 +- uncertainty), same random numbers
        jer_unc = ak.unflatten(JER_SF_UNC.evaluate(flat_x(jet.eta), flat_x(jet_pt_after_jec)), jet_counts)
        corrt1_jer_unc = ak.unflatten(JER_SF_UNC.evaluate(flat_x(corrt1_nomu_eta), flat_x(corrt1_nomu_jec_pt)), corrt1_nomu_counts)
        for vname, sign in [("jerUp", 1.0), ("jerDown", -1.0)]:
            c_var = jer_factor(jer_sf * (1.0 + sign * jer_unc))
            jet_var = ak.with_field(jet, jet_pt_after_jec * c_var, "pt")
            jet_var = ak.with_field(jet_var, jet.mass_before_jer * c_var, "mass")
            corrt1_var_pt = corrt1_jer_factor(corrt1_nomu_jer_sf * (1.0 + sign * corrt1_jer_unc)) * corrt1_nomu_jec_pt
            met_var = compute_met(jet_var["pt"], corrt1_var_pt, electron.pt)
            _, _, v_vars, v_jets = build(jet_var, met_var, electron, electron_sel, muon_sel, False)
            variations[vname] = {"out_vars": v_vars, "out_jets": v_jets}

        # Electron energy scale: pT * (1 +- uncertainty) / Electron energy smear: width +- uncertainty, with same random number
        el_counts = ak.num(electron.pt, axis=1)
        el_args = (flat_x(electron.pt_before_ees), flat_x(electron.r9), flat_x(electron.superclusterEta))
        el_scale_u = ak.unflatten(EL_SMEAR_CORR.evaluate("escale", *el_args), el_counts)
        el_smear_u = ak.unflatten(EL_SMEAR_CORR.evaluate("esmear", *el_args), el_counts)
        el_pt_vars = {"elScaleUp": electron.pt * (1.0 + el_scale_u),
                      "elScaleDown": electron.pt * (1.0 - el_scale_u),
                      "elSmearUp": electron.pt_before_ees * (1.0 + gauss_ees * (ees_sig + el_smear_u)),
                      "elSmearDown": electron.pt_before_ees * (1.0 + gauss_ees * np.maximum((ees_sig - el_smear_u), 0.0))}
        for vname, el_pt in el_pt_vars.items():
            electron_var = ak.with_field(electron, el_pt, "pt")
            electron_sel_var = ak.with_field(electron_sel, el_pt, "pt")
            met_var = compute_met(jet.pt, corrt1metjet.pt, electron_var["pt"])
            _, _, v_vars, v_jets = build(jet, met_var, electron_var, electron_sel_var, muon_sel, False)
            variations[vname] = {"out_vars": v_vars, "out_jets": v_jets}

    return {"sumw": 0.0, "cutflow": cutflow, "cutflow_weight": cutflow_weight, 
            "out_vars": out_vars, "out_jets": out_jets, "theory_sumw": theory_sumw,
            "variations": variations}


# ---------------------------------------------------------------------------------------------------------
# One file
# ---------------------------------------------------------------------------------------------------------
def print_cutflow(out, is_data):
    """Print the cutflow of one file. remain = fraction of all events, step = fraction of the previous cut."""
    raw, wsum = out["cutflow"], out["cutflow_weight"]
    if is_data:
        total = wsum["all"]
    else:
        total = out["sumw"]
    prev = total
    print(f"{'cut':30s} {'raw':>10s} {'weighted':>14s} {'remain':>10s} {'removed':>10s} {'step':>10s}")
    for name in wsum:
        remain = wsum[name] / total if total != 0 else 0.0
        step = wsum[name] / prev if prev != 0 else 0.0
        print(f"{name:30s} {raw[name]:10d} {wsum[name]:14.1f} {100 * remain:9.4f}% {100 * (1 - remain):9.4f}% {100 * step:9.4f}%")
        prev = wsum[name]

def merge(outs):
    """Combine the outputs of the chunks of one file: sums are added, arrays concatenated (float64 -> float32, except weight)"""
    merged = {"sumw": sum(o["sumw"] for o in outs)}
    for key in ["cutflow", "cutflow_weight"]:
        merged[key] = {name: sum(o[key][name] for o in outs) for name in outs[0][key]}
    for key in ["out_vars", "out_jets"]:
        merged[key] = {name: np.concatenate([o[key][name] for o in outs]) for name in outs[0][key]}
        for name, arr in merged[key].items():
            if arr.dtype == np.float64 and name != "weight":
                merged[key][name] = arr.astype(np.float32)
    names = list(dict.fromkeys(n for o in outs for n in o.get("theory_sumw", {})))
    merged["theory_sumw"] = {n: sum(o["theory_sumw"][n] for o in outs if n in o.get("theory_sumw", {})) for n in names}
    merged["variations"] = {}
    for vname in outs[0].get("variations", {}):
        merged["variations"][vname] = {}
        for key in ["out_vars", "out_jets"]:
            d = {name: np.concatenate([o["variations"][vname][key][name] for o in outs]) for name in outs[0]["variations"][vname][key]}
            merged["variations"][vname][key] = {name: (arr.astype(np.float32) if arr.dtype == np.float64 and name != "weight" else arr) for name, arr in d.items()}
    return merged

def process_file(path, is_data, kind, step=200000, met_xy=None, do_alt=False):
    """Read one NanoAOD file in chunks of <step> events, process each chunk and merge the results."""
    f = uproot.open(path)
    tree = f["Events"]
    theory = [] if is_data else [b for b in THEORY_BRANCHES if b in tree.keys()]
    branches = BASE_BRANCHES + (DATA_BRANCHES if is_data else MC_BRANCHES + theory) + ALL_HLT + MET_FILTER_PATHS
    outs = [process_events(ev, is_data, kind, met_xy=met_xy, do_alt=do_alt) for ev in f["Events"].iterate(branches, step_size=step)]
    if not outs:
        outs = [process_events(tree.arrays(branches, entry_stop=0), is_data, kind, met_xy=met_xy, do_alt=do_alt)]  # entry_stop=0 >> empty tree
    out = merge(outs)
    if not is_data:
        out["sumw"] = float(f["Runs"]["genEventSumw"].array(library="np").sum())
    print_cutflow(out, is_data)
    return out