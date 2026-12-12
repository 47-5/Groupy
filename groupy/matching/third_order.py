"""Third-order MG group matchers."""

from groupy import matching


def t_001(mol):
    """HOOC-(CHn)m-COOH   m>2,n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query(
            '[C;H0;!R;D3](=[O;H0;!R;D1])(-[O;H1;!R;D1]){}-[C;H0;!R;D3](=[O;H0;!R;D1])(-[O;H1;!R;D1])'.format(
                '-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_002(mol):
    """NHn-(CHn)m-COOH   m>2,n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query(
            '[N;H0,H1,H2;!R]{}-[C;H0;!R;D3](=[O;H0;!R;D1])(-[O;H1;!R;D1])'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_003(mol):
    """NH2-(CHn)m-OH   m>2,n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[N;H2;!R;D1]{}-[O;H1;!R;D1]'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_004(mol):
    """OH-(CHn)m-OH   m>2,n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[O;H1;!R;D1]{}-[O;H1;!R;D1]'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def _bridged_diol(mol, bridge):
    """Match two alcohol arms, excluding carboxyl carbons from alkyl chains."""
    if not mol.HasSubstructMatch(matching.query(bridge)):
        return 0, ()
    oh = '[O;H1;!R;D1]'
    if len(mol.GetSubstructMatches(matching.query(oh))) < 2:
        return 0, ()
    carbon = '-[C;X4;!R]'
    limit = sum(a.GetAtomicNum() == 6 and not a.IsInRing() for a in mol.GetAtoms())
    matches = []
    # The two ends are interchangeable. Each arm contains at least one carbon.
    for i in range(1, limit // 2 + 1):
        for j in range(i, limit - i + 1):
            query = matching.query(f'{oh}{carbon * i}-{bridge}{carbon * j}-{oh}')
            matches.extend(mol.GetSubstructMatches(query))
    return len(matches), tuple(matches)


def t_005(mol):
    """OH-(CHp)k-O-(CHn)m-OH"""
    return _bridged_diol(mol, '[O;H0;D2;!R]')


def t_006(mol):
    """OH-(CHp)k-S-(CHn)m-OH"""
    return _bridged_diol(mol, '[S;H0;D2;!R]')


def t_007(mol):
    """OH-(CHp)k-NHx-(CHn)m-OH"""
    return _bridged_diol(mol, '[N;H0,H1,H2;!R]')


def t_008(mol):
    """CHp-O-(CHn)m-OH   m>2;p,n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[C;X4;H0,H1,H2;!R][O;H0;!R;D2]{}-[O;H1;!R;D1]'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_009(mol):
    """NH2-(CHn)m-NH2   m>2,n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[N;H2;!R;D1]{}-[N;H2;!R;D1]'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_010(mol):
    """NHk-(CHn)m-NH2   m>2;n=0,1,2;k=0,1"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[N;H0,H1;!R]{}-[N;H2;!R;D1]'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_011(mol):
    """SH-(CHn)m-SH   m>2;n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[S;H1;!R;D1]{}-[S;H1;!R;D1]'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_012(mol):
    """CN-(CHn)m-CN   m>2;n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query('[C;H0;!R;D2](#[N;H0;!R;D1]){}-[C;H0;!R;D2](#[N;H0;!R;D1])'.format('-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_013(mol):
    """COO-(CHn)m-OOC   m>2;n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(3, len(not_in_ring_atoms) + 1):
        query = matching.query(
            '[C;H0;!R;D3](=[O;H0;!R;D1])-[O;H0;!R;D2]{}-[O;H0;!R;D2]-[C;H0;!R;D3](=[O;H0;!R;D1])'.format(
                '-[C;X4;H0,H1,H2;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_014(mol):
    """aC-(CHn=CHm)cyc (fused rings)   m,n=0,1"""
    query = matching.query('[c;H0;R2;D3]@&-[C;H0,H1;R]@&=[C;H0,H1;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_015(mol):
    """aC-aC (different rings)"""
    query = matching.query('[c;H0;R1;D3]!@&-[c;H0;R1;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_016(mol):
    """aC-CHncyc (different rings)   n=0,1"""
    query = matching.query('[c;H0;R1;D3]!@&-[C;H0,H1;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_017(mol):
    """aC-CHncyc (fused rings), n=0,1 per Tables S4/S7."""
    query = matching.query('[c;H0;R2;D3]@&-[C;H0,H1;X4;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_018(mol):
    """aC-(CHn)m-aC m>1 n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(2, len(not_in_ring_atoms) + 1):
        query = matching.query('[c;H0;R;D3]{}-[c;H0;R;D3]'.format('-[C;X4;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_019(mol):
    """aC-(CHn)m-CHcyc m>0 n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(1, len(not_in_ring_atoms) + 1):
        query = matching.query('[c;H0;R;D3]{}-[C;H1;R;D3]'.format('-[C;X4;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_020(mol):
    """CHcyc-CHcyc (different rings)"""
    query = matching.query('[C;H1;R;D3]-&!@[C;H1;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_021(mol):
    """CHcyc-(CHn)m-CHcyc (different rings)   m>0, n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(1, len(not_in_ring_atoms) + 1):
        query = matching.query('[C;H1;R;D3]{}!@&-[C;H1;R;D3]'.format('!@&-[C;X4;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_022(mol):
    """CH multiring"""
    query = matching.query('[C;H1;!R1&R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_023(mol):
    """C multiring"""
    query = matching.query('[C;H0;!R1&R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_024(mol):
    """aC-CHm-aC (different rings)   m=0,1,2"""
    query = matching.query('[c;H0;R1]-[C;X4;!R]-[c;H0;R1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_025(mol):
    """aC-(CHm=CHn)-aC (different rings)   m,n=0,1,2"""
    query = matching.query('[c;H0;R1;D3]-[C;H0,H1,H2;!R]=[C;H0,H1,H2;!R]-[c;H0;R1;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_026(mol):  # todo 芳香性
    """(CHm=C)cyc-CH=CH-(C=CHn)cyc (different rings)   m,n没有限制"""
    query = matching.query('[C;R]=[C;H0;R]-[C;H1;!R]=[C;H1;!R]-[C;H0;R]=[C;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_027(mol):  # todo 芳香性
    """(CHm=C)cyc-CHp-(C=CHn)cyc (different rings)   m,n,p没有限制"""
    query = matching.query('[C;R]=[C;H0;R]-[C;X4;!R]-[C;H0;R]=[C;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_028(mol):
    """aC-CO-aC (different rings)"""
    query = matching.query('[c;H0;R1;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[c;H0;R1;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_029(mol):
    """aC-CHm-CO-aC (different rings)   m=0,1,2"""
    query = matching.query('[c;H0;R;D3]-[C;X4;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_030(mol):  # todo 芳香性
    """aC-CO-(C=CHn)cyc (different rings)"""
    query = matching.query('[c;H0;R1;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H0;R;D3]=[C;H0,H1;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_031(mol):
    """aC-CO-CO-aC (different rings)"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H0;!R;D3](=[O;H0;!R;D1])-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_032(mol):
    """aC-COcyc (fused rings)"""
    query = matching.query('[c;H0;R2;D3]@&-[C;R;H0;D3](=[O;H0;!R;D1])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_033(mol):
    """aC-CO-(CHn)m-CO-aC (different rings)   m>0;n=0,1,2"""
    not_in_ring_atoms = [atom for atom in mol.GetAtoms() if not atom.IsInRing()]
    match_list = ()
    for i in range(1, len(not_in_ring_atoms) + 1):
        query = matching.query(
            '[c;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1]){}-[C;H0;!R;D3](=[O;H0;!R;D1])-[c;H0;R;D3]'.format('-[C;X4;!R]' * i))
        match_list += mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_034(mol):
    """aC-CO-CHn,cyc (different rings)   n=0,1"""
    query = matching.query('[c;H0;R1;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[C;H0,H1;X4;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_035(mol):
    """aC-CO-NHn-aC (different rings)   n=0,1"""
    query = matching.query('[c;H0;R;D3]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H0,H1;!R]-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_036(mol):
    """aC-NHnCONHm-aC (different rings)   m,n=0,1"""
    query = matching.query('[c;H0;R;D3]-[N;H0,H1;!R]-[C;H0;!R;D3](=[O;H0;!R;D1])-[N;H0,H1;!R]-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_037(mol):
    """aC-CO-Ncyc (different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[C;H0;!R;D3](=[O;H0;!R;D1])!@&-[N;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_038(mol):
    """aC-Scyc (fused rings)"""
    query = matching.query('[c;H0;R2;D3]@[S,s;H0;D2;R1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_039(mol):
    """aC-S-aC (different rings)"""
    query = matching.query('[c;H0;R1;D3]!@&-[S;H0;D2;!R]!@&-[c;H0;R1;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_040(mol):  # todo  ?
    """aC-POn-aC (different rings)   n=0,1,2,3,4"""
    query0 = matching.query('[c;H0;R1;D3]-[P;H0,H1;!R]-[c;H0;R1;D3]')
    query1 = matching.query('[c;H0;R1;D3]-[O;H0;D2;!R]-[P;!R]-[O;H0;D2;!R]-[c;H0;R1;D3]')
    match_list = mol.GetSubstructMatches(query0) + mol.GetSubstructMatches(query1)
    return len(match_list), match_list


def t_041(mol):
    """aC-SOn-aC (different rings)   n=1,2,3,4"""
    query1 = matching.query('[c;H0;R1;D3]-[S;H0;D3;!R](=[O;!R;H0;D1])-[c;H0;R1;D3]')
    query2 = matching.query('[c;H0;R1;D3]-[S;H0;D4;!R](=[O;!R;H0;D1])(=[O;!R;H0;D1])-[c;H0;R1;D3]')
    query3 = matching.query('[c;H0;R1;D3]-[O;H0;D2;!R]-[S;H0;D3;!R](=[O;!R;H0;D1])-[O;H0;D2;!R]-[c;H0;R1;D3]')
    query4 = matching.query(
        '[c;H0;R1;D3]-[O;H0;D2;!R]-[S;H0;D4;!R](=[O;!R;H0;D1])(=[O;!R;H0;D1])-[O;H0;D2;!R]-[c;H0;R1;D3]')
    match_list = mol.GetSubstructMatches(query1) + mol.GetSubstructMatches(query2) + mol.GetSubstructMatches(
        query3) + mol.GetSubstructMatches(query4)
    return len(match_list), match_list


def t_042(mol):
    """aC-NHncyc (fused rings)   n=0,1"""
    query = matching.query('[c;H0;R2;D3]@[N,n;H0,H1;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_043(mol):
    """aC-NH-aC (different rings)"""
    query = matching.query('[c;H0;R;D3]-[N;H1;!R;D2]-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_044(mol):
    """aC-(C=N)cyc (different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[c,C;H0;R;D3]=,:[n,N;H0;R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_045(mol):
    """aC-(N=CHn)cyc (fused rings)   n=0,1"""
    query = matching.query('[c;H0;R2;D3]@[n,N;H0;R;D2]=,:;@[c,C;H0,H1;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_046(mol):
    """aC-(CHn=N)cyc (fused rings)   n=0,1"""
    query = matching.query('[c;H0;R2;D3]@[c,C;H0,H1;R]=,:;@[n,N;H0;D2;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_047(mol):
    """aC-O-CHn-aC (different rings)   n=0,1,2"""
    query = matching.query('[c;H0;R;D3]-[O;H0;!R;D2]-[C;X4;!R]-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_048(mol):
    """aC-O-aC (different rings)"""
    query = matching.query('[c;H0;R;D3]-[O;H0;!R;D2]-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_049(mol):
    """aC-CHn-O-CHm-aC (different rings)   m,n=0,1,2"""
    query = matching.query('[c;H0;R;D3]-[C;X4;!R]-[O;H0;!R;D2]-[C;X4;!R]-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_050(mol):
    """aC-Ocyc (fused rings)"""
    query = matching.query('[c;H0;R2;D3]@[O,o;H0;R;D2]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


# Count a ring, not a fusion atom (Table 6). Recursive SMARTS constrain
# the adjacent aromatic ring without consuming its atoms in overlap tests.
_FUSION_C = '[c;R2;$([c](:a)(:a):a)]'
_FUSED_EDGE = f'{_FUSION_C}1:{_FUSION_C}'


def t_051(mol):
    """AROMFUSED[2]"""
    query = matching.query(_FUSED_EDGE + ':[cH]:[cH]:[cH]:[cH]:1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_052(mol):
    """AROMFUSED[2]s1"""
    query = matching.query(_FUSED_EDGE + ':c(!@[*]):[cH]:[cH]:[cH]:1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_053(mol):
    """AROMFUSED[2]s2"""
    query = matching.query(_FUSED_EDGE + ':[cH]:c(!@[*]):[cH]:[cH]:1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_054(mol):
    """AROMFUSED[2]s2s3"""
    query = matching.query('[*]!@[c]1[c](!@[*])[c;H1][c;R2]([c])[c;R2]([c])[c;H1]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_055(mol):
    """AROMFUSED[2]s1s4"""
    query = matching.query('[c;H1]1[c](!@[*])[c;R2]([c])[c;R2]([c])[c](!@[*])[c;H1]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_056(mol):
    """AROMFUSED[2]s1s2"""
    query = matching.query('[c;H1]1[c](!@[*])[c](!@[*])[c;R2]([c])[c;R2]([c])[c;H1]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_057(mol):
    """AROMFUSED[2]s1s3"""
    query = matching.query('[c;H1]1[c](!@[*])[c;H1][c;R2]([c])[c;R2]([c])[c](!@[*])1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_058(mol):
    """AROMFUSED[3]"""
    query = matching.query('[c][c;R2]1[c;R3]([c])[c;R2]([c])ccc1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_059(mol):
    """AROMFUSED[4a]"""
    query = matching.query('[c;H1][c;R2]1[c;R2]([c])[c;H1][c;R2]([c])[c;R2]([c])[c;H1]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_060(mol):
    """AROMFUSED[4a]s1"""
    query = matching.query('[*]!@[c]1[c;R2]([c])[c;R2]([c])[c;H1][c;R2]([c])[c;R2]1([c])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_061(mol):
    """AROMFUSED[4a]s1s4"""
    query = matching.query('[*]!@[c]1[c;R2]([c])[c;R2]([c])[c](!@[*])[c;R2]([c])[c;R2]1([c])')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_062(mol):
    """AROMFUSED[4p]"""
    query = matching.query('[c;H1]1[c;!R1]([c])[c;!R1]([c])[c;!R1]([c])[c;!R1]([c])[c;H1]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_063(mol):
    """AROMFUSED[4p]s3s4"""
    query = matching.query('[*]!@[c]1[c;!R1]([c])[c;!R1]([c])[c;!R1]([c])[c;!R1]([c])[c]1!@[*]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_064(mol):
    """PYRIDINE.FUSED[2]"""
    query = matching.query('[n;H0;R1;D2]1[c;H1;R1;D2][c;H1;R1;D2][c;H1;R1;D2][c;H0;R2;D3](a)[c;H0;R2;D3]1(a)')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_065(mol):
    """PYRIDINE.FUSED[2-iso]"""
    query = matching.query('[n;H0;R1;D2]1[c;H1;R1;D2][c;H1;R1;D2][c;H0;R2;D3](a)[c;H0;R2;D3](a)[c;H1;R1;D2]1')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_066(mol):
    """PYRIDINE.FUSED[4]"""
    query = matching.query('[n;H0;R1;D2]1[c;H0;R2;D3](a)[c;H0;R2;D3](a)[c;H1;R1;D2][c;H0;R2;D3](a)[c;H0;R2;D3]1(a)')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_067(mol):
    """aC-N-CHcyc(different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[N]!@&-[C;H1;R]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_068(mol):
    """N multiring"""
    query = matching.query('[N;R&!R1]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_069(mol):
    """Ncyc-(CH2)3-Ncyc(different rings)"""
    query = matching.query('[N;H0;R;D3]!@&-[C;H2][C;H2][C;H2]!@&-[N;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_070(mol):
    """aC-COCH2CH2-aC(different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[C;H0](=[O;H0;!R;D1])[C;H2][C;H2]!@&-[c;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_071(mol):
    """aC-O-(CH2)2-Ncyc(different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[O;H0;D2]-[C;H2][C;H2]!@&-[N;H0;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_072(mol):
    """aC-CH(OH)(CH2)2-CHcyc(different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[C;H1]([O;H1;!R;D1])-[C;H2][C;H2]!@&-[C;H1;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_073(mol):
    """Ncyc-(CH2)2-CHcyc(different rings)"""
    query = matching.query('[N;H0;R;D3]!@&-[C;H2][C;H2]!@&-[C;H1;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list


def t_074(mol):
    """aC-CONHCH2-CHcyc(different rings)"""
    query = matching.query('[c;H0;R;D3]!@&-[C;H0;D3](=[O;H0;!R;D1])[N;H1;D2][C;H2]!@&-[C;H1;R;D3]')
    match_list = mol.GetSubstructMatches(query)
    return len(match_list), match_list
