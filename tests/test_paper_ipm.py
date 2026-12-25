from experiments.figures import paper_ipm as pi

FAMILY_SIZE = {
    "HbQvsHubTally": 15, "HbQvsHubRTally": 15, "HbQvsHubDtwoTally": 15, "HbStackTally": 15,
    "HbStackDtwoTally": 15, "HbVsRawTally": 15, "PfMaxVsZcaTally": 5, "PfMaxVsZcaRTally": 5,
    "PfMaxVsZcaDtwoTally": 5, "PfMaxVsPopTally": 5, "PfVsRefTally": 25, "PfVsRefDtwoTally": 25,
    "PfSideMaxTally": 5, "PfSideKcentTally": 5, "PfSideRecTally": 5, "PfSideDtwoTally": 15,
}  # fmt: skip


def test_tallies_sum_to_the_family_size_and_raw_music_matches():
    nums = pi.build()
    assert {n for n in nums if n.endswith("Tally")} == set(FAMILY_SIZE)
    for name, size in FAMILY_SIZE.items():
        assert sum(int(x) for x in nums[name][0].split(" / ")) == size, name
    # the value of \numRawMusic
    assert pi.pn.f(pi.Run().S("hubness", "music", "raw"), 4) == "0.0014"
