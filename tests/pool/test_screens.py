"""The two web screens, driven in a real browser against the fake apps in fake_api.py."""
from __future__ import annotations

import re

import pytest

from fake_api import TOKEN, Manager, Member, line, member, model_state, pending

sync_api = pytest.importorskip("playwright.sync_api")
expect = sync_api.expect
expect.set_options(timeout=5000)


@pytest.fixture(scope="module")
def browser():
    with sync_api.sync_playwright() as playwright:
        browser = playwright.chromium.launch()
        yield browser
        browser.close()


@pytest.fixture
def page(browser):
    """A fresh page. The test fails if the console shows an error or the security policy blocks anything."""
    context = browser.new_context(viewport={"width": 1200, "height": 900})
    page = context.new_page()
    page.problems = []
    page.on("pageerror", lambda error: page.problems.append(str(error)))
    page.on("console", lambda m: m.type == "error" and not page.expecting_errors(m.text)
            and page.problems.append(m.text))
    page.allowed_errors = []
    page.expecting_errors = lambda text: any(part in text for part in page.allowed_errors)
    page.add_init_script("document.addEventListener('securitypolicyviolation',"
                         " e => console.error('CSP blocked ' + e.violatedDirective + ' ' + e.blockedURI))")
    yield page
    context.close()
    assert page.problems == []


@pytest.fixture
def manager():
    fake = Manager().start()
    yield fake
    fake.close()


def open_manager(page, manager):
    page.goto(manager.url + "#" + TOKEN)
    expect(page.locator("#app")).to_be_visible()


def test_manager_signs_in_with_the_token_and_clears_it(page, manager):
    manager.state["pool"]["name"] = "Studio pool"
    open_manager(page, manager)
    expect(page.locator("h1")).to_have_text("Studio pool")
    assert page.url == manager.url
    assert manager.called("/api/login") == [{"token": TOKEN}]
    assert manager.posts[0][2]["X-Pool"] == "1"


def test_manager_without_the_token_says_where_to_look(page, manager):
    page.allowed_errors.append("401")
    page.goto(manager.url)
    expect(page.get_by_text("Open the address printed by the manager app")).to_be_visible()
    expect(page.locator("#app")).to_be_hidden()
    assert TOKEN not in page.url


def test_waiting_machines_show_their_code_and_can_be_accepted_or_refused(page, manager):
    open_manager(page, manager)
    expect(page.locator("#waiting")).to_be_hidden()
    manager.state["pending"] = [pending("a1", "Asha's laptop", "123 456"), pending("b2", "Ben's PC", "987 654")]
    asha = page.locator("#waiting article").filter(has_text="Asha's laptop")
    expect(asha.locator(".code")).to_have_text("123 456")
    expect(asha).to_contain_text("RTX 3060, 12 GB")
    expect(asha).to_contain_text("Check that this code matches the one on their screen")
    assert asha.locator(".code").evaluate("e => parseFloat(getComputedStyle(e).fontSize)") >= 44
    asha.get_by_role("button", name="Accept").click()
    expect(page.locator("#waiting article")).to_have_count(1)
    page.locator("#waiting").get_by_role("button", name="Refuse").click()
    expect(page.locator("#waiting")).to_be_hidden()
    assert manager.called("/api/accept") == [{"id": "a1"}]
    assert manager.called("/api/refuse") == [{"id": "b2"}]
    assert all(headers["X-Pool"] == "1" for _, _, headers in manager.posts)


def test_manager_shows_why_a_change_failed(page, manager):
    page.allowed_errors.append("400")
    manager.state["pending"] = [pending("a1", "Asha's laptop")]
    manager.errors["/api/accept"] = "That machine stopped waiting"
    open_manager(page, manager)
    page.get_by_role("button", name="Accept").click()
    expect(page.get_by_role("alert")).to_have_text("That machine stopped waiting")
    expect(page.get_by_role("button", name="Accept")).to_be_enabled()


def two_machine_pool(manager):
    manager.state["members"] = [member("a", "Asha's laptop", line=1, role="helper"),
                                member("b", "Ben's PC", line=1, role="lead")]
    manager.state["lines"] = [line(1, ("a", "Asha's laptop", 10), ("b", "Ben's PC", 30))]


def node(page, id):
    return page.locator(f'#map .node[data-member="{id}"]')


def test_map_draws_each_machines_share_of_a_line_to_scale(page, manager):
    two_machine_pool(manager)
    open_manager(page, manager)
    expect(page.locator("#map")).to_contain_text("Line 1 · serving")
    expect(node(page, "a")).to_contain_text("25%")
    expect(node(page, "b")).to_contain_text("75% · leads")
    narrow, wide = (float(node(page, id).locator("rect").get_attribute("width")) for id in "ab")
    assert wide / narrow == pytest.approx(3, rel=0.02)
    expect(page.locator("#map-summary")).to_have_text("1 line · 2 machines online · 0 chats")


def test_map_keeps_spare_and_offline_machines_apart(page, manager):
    two_machine_pool(manager)
    manager.state["members"] += [member("c", "Chen's Mac"), member("d", "Dev box", online=False, role=None)]
    open_manager(page, manager)
    expect(page.locator("#map")).to_contain_text("Spare machines")
    expect(page.locator("#map")).to_contain_text("Offline")
    expect(node(page, "c")).to_have_class(re.compile("spare"))
    expect(node(page, "d")).to_have_class(re.compile("gone"))


def test_map_moves_a_machine_without_redrawing_it_and_marks_it_lost(page, manager):
    two_machine_pool(manager)
    manager.state["members"].append(member("c", "Chen's Mac"))
    open_manager(page, manager)
    node(page, "c").evaluate("e => e.dataset.same = 'yes'")
    assert node(page, "c").evaluate("e => getComputedStyle(e).transitionDuration") != "0s"
    manager.state["members"][0]["online"] = False
    manager.state["lines"] = [line(1, ("a", "Asha's laptop", 10), ("c", "Chen's Mac", 10), ("b", "Ben's PC", 20))]
    expect(node(page, "a")).to_have_class(re.compile("offline"))
    expect(node(page, "c")).to_have_class(re.compile("helper"))
    expect(node(page, "c")).to_have_attribute("data-same", "yes")


def test_map_shows_a_line_loading_and_then_serving(page, manager):
    two_machine_pool(manager)
    manager.state["lines"][0].update(state="loading", progress=0.3)
    open_manager(page, manager)
    expect(page.locator("#map")).to_contain_text("Line 1 · loading 30%")
    expect(page.locator("#map .link")).to_have_class("link loading")
    expect(page.locator("#map .fill")).to_have_count(1)
    manager.state["lines"][0].update(state="ready", progress=1.0)
    expect(page.locator("#map")).to_contain_text("Line 1 · serving")
    expect(page.locator("#map .fill")).to_have_count(0)
    manager.state["lines"][0]["state"] = "failed"
    expect(page.locator("#map")).to_contain_text("Line 1 · stopped")
    expect(page.locator("#map .link")).to_have_class("link failed")


def chat(member, line=1, state="writing", tokens=213, moves=0):
    return {"member": member, "line": line, "state": state, "tokens": tokens, "moves": moves}


def test_map_marks_live_chats_on_their_line_and_moves_them(page, manager):
    two_machine_pool(manager)
    manager.state["lines"].append(line(2, ("c", "Chen's Mac", 40)))
    manager.state["members"].append(member("c", "Chen's Mac", line=2, role="lead"))
    manager.state["chats"] = [chat("Asha"), chat("Ben", None, "waiting")]
    open_manager(page, manager)
    dot = page.locator("#map .chat").first
    expect(page.locator("#map .chat")).to_have_count(2)
    expect(dot).to_have_class("chat writing")
    expect(page.locator("#map .chat.waiting")).to_have_count(1)
    expect(page.locator("#hub-text")).to_have_text("Manager app · 1 chat waiting")
    assert dot.locator("circle").evaluate("e => getComputedStyle(e).animationName") == "run"
    before = dot.evaluate("e => (e.dataset.same = 'yes', e.style.transform)")
    manager.state["chats"][0].update(line=2, moves=1)
    page.wait_for_function("b => document.querySelector('#map .chat').style.transform !== b", arg=before)
    expect(dot).to_have_attribute("data-same", "yes")
    page.emulate_media(reduced_motion="reduce")
    assert dot.locator("circle").evaluate("e => getComputedStyle(e).animationName") == "none"


def test_each_line_shows_measured_speed_next_to_the_estimate(page, manager):
    two_machine_pool(manager)
    manager.state["chats"] = [chat("Asha", moves=1)]
    open_manager(page, manager)
    card = page.locator("#lines article")
    expect(card).to_contain_text("41 tokens a second measured, 45 estimated")
    expect(card).to_contain_text("0.4 seconds measured")
    expect(card).to_contain_text("Asha's laptop: 25% of the model")
    expect(card).to_contain_text("Asha is getting a reply: 213 tokens (moved 1 time)")
    manager.state["lines"][0].update(ms_measured=None, first_word_ms=None)
    expect(card).to_contain_text("Not measured yet · 45 estimated")


def test_model_download_and_loading_progress_then_ready_or_failed(page, manager):
    open_manager(page, manager)
    current = page.locator("#current")
    expect(current).to_contain_text("No model chosen yet")
    manager.state["model"] = model_state(state="downloading", progress=0.4)
    expect(current).to_contain_text("Downloading: 40%")
    assert page.locator("#model-progress").evaluate("e => e.value") == pytest.approx(0.4)
    manager.state["model"] = model_state(state="loading", progress=0.75)
    expect(current).to_contain_text("Loading onto the machines: 75%")
    manager.state["model"] = model_state()
    expect(current).to_contain_text("Ready. Members can chat.")
    expect(page.locator("#model-progress")).to_be_hidden()
    manager.state["model"] = model_state(state="failed", error="Not enough disk space")
    expect(current).to_contain_text("Not enough disk space")


def test_stopping_the_model_asks_first_inside_the_page(page, manager):
    manager.state["model"] = model_state()
    open_manager(page, manager)
    page.get_by_role("button", name="Stop the model").click()
    expect(page.get_by_text("Stop the model? Chats stop")).to_be_visible()
    page.get_by_role("button", name="Cancel").click()
    assert manager.called("/api/stop") == []
    page.get_by_role("button", name="Stop the model").click()
    page.get_by_role("button", name="Stop it").click()
    expect(page.locator("#current")).to_contain_text("No model chosen yet")
    assert manager.called("/api/stop") == [{}]

REPO = "bartowski/Qwen_Qwen3.6-35B-A3B-GGUF"


def test_picker_lists_files_with_what_they_need_and_marks(page, manager):
    open_manager(page, manager)
    page.get_by_role("button", name=re.compile("Qwen3.6 35B-A3B")).click()
    rows = page.locator("#files tr")
    expect(rows).to_have_count(4)
    best = rows.filter(has_text="Q4_K_M")
    for text in ("Recommended", "Good", "22.3 GB", "23.5 GB", "about 33 tokens a second", "Asha's laptop"):
        expect(best).to_contain_text(text)
    expect(best.get_by_role("radio")).to_be_checked()
    expect(rows.filter(has_text="IQ4_XS")).to_contain_text("Fastest")
    expect(rows.filter(has_text="Q6_K")).to_contain_text("Only one copy fits")
    expect(rows.filter(has_text="Q8_0")).to_contain_text("Doesn't fit")
    expect(rows.filter(has_text="Q8_0").get_by_role("radio")).to_be_disabled()


def test_picker_takes_any_repo_and_reads_again_for_a_new_chat_length(page, manager):
    page.allowed_errors.append("404")
    manager.repos["someone/Other-GGUF"] = manager.repos[REPO][2:]
    open_manager(page, manager)
    page.get_by_label("Or any model").fill("https://huggingface.co/someone/Other-GGUF")
    page.get_by_role("button", name="Find").click()
    expect(page.locator("#files tr")).to_have_count(2)
    page.get_by_label("Chat length").select_option("65536")
    expect(page.locator("#files tr")).to_have_count(2)
    page.wait_for_timeout(100)
    assert [q["ctx"] for q in manager.file_queries] == ["32768", "65536"]
    page.get_by_label("Or any model").fill("nobody/nothing")
    page.get_by_label("Or any model").press("Enter")
    expect(page.locator("#files-note")).to_have_text("No such model on Hugging Face")
    expect(page.locator("#files-table")).to_be_hidden()


def test_one_button_starts_the_chosen_file(page, manager):
    open_manager(page, manager)
    page.get_by_role("button", name=re.compile("Qwen3.6 35B-A3B")).click()
    page.locator("#files tr").filter(has_text="IQ4_XS").get_by_role("radio").check()
    page.get_by_label("Chat length").select_option("16384")
    expect(page.locator("#files tr").filter(has_text="IQ4_XS").get_by_role("radio")).to_be_checked()
    page.get_by_label("Chats at once per line").select_option("4")
    page.get_by_role("button", name="Use this model").click()
    expect(page.locator("#current")).to_contain_text("Downloading: 10%")
    assert manager.called("/api/model") == [
        {"repo": REPO, "path": "Qwen3.6-35B-A3B-IQ4_XS.gguf", "ctx": 16384, "slots": 4}]


def test_changing_a_running_model_asks_first(page, manager):
    manager.state["model"] = model_state()
    open_manager(page, manager)
    page.get_by_role("button", name=re.compile("Qwen3.6 35B-A3B")).click()
    page.get_by_role("button", name="Use this model").click()
    expect(page.locator("#replace")).to_contain_text("The pool is running Qwen3.6 35B-A3B")
    page.get_by_role("button", name="Keep the current one").click()
    assert manager.called("/api/model") == []
    page.get_by_role("button", name="Use this model").click()
    page.get_by_role("button", name="Change model").click()
    expect(page.locator("#current")).to_contain_text("Downloading")
    expect(page.locator("#replace")).to_be_hidden()
    assert len(manager.called("/api/model")) == 1


@pytest.mark.parametrize("path", ["/home/asha/models/mine.gguf", "D:\\models\\mine.gguf"])
def test_a_file_on_this_computer_can_be_used(page, manager, path):
    open_manager(page, manager)
    page.get_by_label("Or any model").fill(path)
    page.get_by_role("button", name="Find").click()
    page.get_by_role("button", name="Use this model").click()
    expect(page.locator("#current")).to_contain_text("Downloading")
    assert manager.called("/api/model") == [{"local": path, "ctx": 32768, "slots": 2}]


def test_machines_list_shows_link_memory_warnings_and_trust(page, manager):
    manager.state["members"] = [member("a", "Asha's laptop", link="wifi", warn="On battery", trusted=True),
                                member("b", "Ben's PC", line=1, role="lead")]
    open_manager(page, manager)
    asha = page.locator("#machines article").filter(has_text="Asha's laptop")
    for text in ("Wi-Fi", "10.1 GB free of 12.0 GB".replace("12.0", "12"), "On battery", "Spare"):
        expect(asha).to_contain_text(text)
    expect(asha.get_by_label("Trusted machine")).to_be_checked()
    ben = page.locator("#machines article").filter(has_text="Ben's PC")
    expect(ben).to_contain_text("Cable")
    expect(ben).to_contain_text("Leads line 1")
    ben.get_by_label("Trusted machine").check()
    expect(ben.get_by_label("Trusted machine")).to_be_enabled()
    assert manager.called("/api/trust") == [{"id": "b", "trusted": True}]


def test_removing_a_machine_asks_first(page, manager):
    manager.state["members"] = [member("a", "Asha's laptop")]
    open_manager(page, manager)
    card = page.locator("#machines article")
    card.get_by_role("button", name="Remove", exact=True).click()
    expect(card).to_contain_text("Remove Asha's laptop?")
    page.wait_for_timeout(1100)  # a refresh must not close the question
    assert manager.called("/api/remove") == []
    card.get_by_role("button", name="Remove it").click()
    expect(card).to_have_count(0)
    assert manager.called("/api/remove") == [{"id": "a"}]


def test_join_link_and_command_can_be_copied(page, manager):
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    open_manager(page, manager)
    command = "python -m pool join pool://10.0.0.5:7443/ab12cd34"
    expect(page.locator("#command")).to_have_text(command)
    page.get_by_role("button", name="Copy command").click()
    expect(page.get_by_role("button", name="Copied")).to_be_visible()
    assert page.evaluate("navigator.clipboard.readText()") == command


def test_activity_lists_events_and_changes_are_announced(page, manager):
    two_machine_pool(manager)
    open_manager(page, manager)
    expect(page.get_by_text("Nothing has happened yet.")).to_be_visible()
    manager.state["events"] = [{"t": 1767000000, "kind": "join", "text": "Asha's laptop was accepted"}]
    expect(page.locator("#activity li")).to_contain_text("Asha's laptop was accepted")
    manager.state["members"][0]["online"] = False
    expect(page.locator("#announce")).to_have_text("Asha's laptop went offline")
    assert page.locator("#announce").get_attribute("aria-live") == "polite"


def test_manager_recovers_after_the_app_was_away_and_keeps_typing(page, manager):
    page.allowed_errors += ["Failed to load resource", "ERR_CONNECTION"]
    manager.state["pending"] = [pending("a1", "Asha's laptop")]
    open_manager(page, manager)
    box = page.get_by_label("Or any model")
    box.fill("half/typed")
    box.focus()
    manager.stop()
    expect(page.locator("#away")).to_be_visible()
    manager.state["pool"]["name"] = "Back again"
    manager.start()
    expect(page.locator("h1")).to_have_text("Back again")
    expect(page.locator("#away")).to_be_hidden()
    expect(box).to_have_value("half/typed")
    expect(box).to_be_focused()


HOSTILE = '<img src=x onerror="window.pwned=1">javascript:alert(1)<script>window.pwned=2</script>'
WIDTHS = (360, 700, 1200)


def assert_no_sideways_scroll(page):
    for width in WIDTHS:
        page.set_viewport_size({"width": width, "height": 800})
        page.wait_for_timeout(150)
        assert page.evaluate("document.documentElement.scrollWidth") <= width, width


def assert_big_targets(page):
    small = page.evaluate("""[...document.querySelectorAll(`button, input:not([type=radio]):not([type=checkbox]),
        select, summary, textarea`)].filter(e => e.offsetParent && e.getBoundingClientRect().height < 44)
        .map(e => e.outerHTML)""")
    assert small == []


def busy_pool(manager, name=None):
    """Every part of the manager page filled in, with long or hostile text if asked."""
    two_machine_pool(manager)
    state = manager.state
    state["pending"] = [pending("p1", name or "Priyanka's very long named gaming laptop")]
    state["members"] += [member("c", name or "Chen's Mac", link="wifi", warn=name or "On battery"),
                         member("d", "Dev box", online=False, role=None)]
    state["lines"].append(line(2, ("e", name or "Studio tower", 40), state="loading", progress=0.6))
    state["members"].append(member("e", name or "Studio tower", line=2, role="lead"))
    state["chats"] = [chat(name or "Asha"), chat("Ben", state="reading"), chat("Dev", None, "waiting")]
    state["model"] = model_state(error=name, **({"name": name, "file": name, "quant": name} if name else {}))
    state["events"] = [{"t": 1767000000, "kind": "join", "text": name or "Asha's laptop was accepted"}]
    if name:
        state["pool"]["name"] = name
        for file in manager.repos[REPO]:
            file.update(quality=name, warning=name, machines=[name], quant=name)


def test_manager_fits_narrow_and_wide_screens(page, manager):
    busy_pool(manager)
    open_manager(page, manager)
    page.get_by_role("button", name=re.compile("Qwen3.6 35B-A3B")).click()
    expect(page.locator("#files tr")).to_have_count(4)
    assert_no_sideways_scroll(page)
    assert_big_targets(page)


def test_manager_treats_every_name_as_plain_text(page, manager):
    busy_pool(manager, HOSTILE)
    open_manager(page, manager)
    page.get_by_role("button", name=re.compile("Qwen3.6 35B-A3B")).click()
    expect(page.locator("#files tr")).to_have_count(4)
    expect(page.locator("#waiting")).to_contain_text(HOSTILE)
    assert page.evaluate("window.pwned") is None
    assert page.locator("img, main script, a[href^='javascript']").count() == 0
    assert_no_sideways_scroll(page)


def test_manager_can_be_used_with_the_keyboard(page, manager):
    manager.state["pending"] = [pending("a1", "Asha's laptop")]
    open_manager(page, manager)
    page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Accept")).to_be_focused()
    assert page.evaluate("getComputedStyle(document.activeElement).outlineStyle") == "solid"
    page.keyboard.press("Enter")
    expect(page.locator("#waiting")).to_be_hidden()
    assert manager.called("/api/accept") == [{"id": "a1"}]


@pytest.fixture
def pool_member():
    fake = Member().start()
    yield fake
    fake.close()


def open_member(page, pool_member):
    page.goto(pool_member.url)
    expect(page.locator("h1")).to_have_text(pool_member.state["pool"])


def test_member_sees_the_pairing_code_while_waiting(page, pool_member):
    pool_member.state.update(status="pending", code="482 915", model=None, role=None)
    open_member(page, pool_member)
    expect(page.locator("#code")).to_have_text("482 915")
    assert page.locator("#code").evaluate("e => parseFloat(getComputedStyle(e).fontSize)") >= 52
    expect(page.get_by_text("check that it matches the one on their screen")).to_be_visible()
    pool_member.state["manager_online"] = False
    expect(page.get_by_text("The manager is offline right now")).to_be_visible()


def test_member_gets_clear_pages_for_refused_removed_and_offline(page, pool_member):
    pool_member.state["status"] = "refused"
    open_member(page, pool_member)
    expect(page.get_by_role("heading", name="The manager didn't accept this machine")).to_be_visible()
    pool_member.state["status"] = "removed"
    expect(page.get_by_role("heading", name="This machine was removed from the pool")).to_be_visible()
    expect(page.locator("#pane-refused")).to_be_hidden()
    pool_member.state.update(status="accepted", manager_online=False)
    expect(page.get_by_role("heading", name="The manager is offline")).to_be_visible()
    pool_member.state["manager_online"] = True
    expect(page.locator("#pane-offline")).to_be_hidden()


def test_member_status_strip_and_sharing_switch(page, pool_member):
    pool_member.state["warn"] = "On battery"
    open_member(page, pool_member)
    strip = page.locator("#strip")
    for text in ("Qwen3.6 35B-A3B · ready", "Sharing: leads line 1", "On battery"):
        expect(strip).to_contain_text(text)
    switch = page.get_by_role("switch", name="Share this machine")
    expect(switch).to_have_attribute("aria-checked", "true")
    switch.click()
    expect(switch).to_have_attribute("aria-checked", "false")
    expect(strip).to_contain_text("Not sharing")
    switch.press("Enter")
    expect(strip).to_contain_text("ready as a spare")
    assert pool_member.called("/api/share") == [{"on": False}, {"on": True}]
    assert pool_member.posts[0][2]["X-Pool"] == "1"


def say(page, text):
    page.get_by_label("Your message").fill(text)
    page.get_by_label("Your message").press("Enter")


def test_chat_streams_the_reply_and_sends_the_history(page, pool_member):
    pool_member.replies = [[("say", "Hel"), ("wait", 0.5), ("say", "lo.")], [("say", "Again.")]]
    open_member(page, pool_member)
    say(page, "Hi")
    reply = page.locator(".msg.assistant .answer")
    expect(reply).to_have_text("Hel")
    expect(reply).to_have_text("Hello.")
    expect(page.locator("#announce")).to_have_text("Reply finished")
    expect(page.get_by_label("Your message")).to_have_value("")
    page.get_by_label("Your message").fill("More")
    page.get_by_role("button", name="Send").click()
    expect(reply.nth(1)).to_have_text("Again.")
    sent = pool_member.called("/v1/chat/completions")[1]
    assert sent["stream"] is True
    assert sent["messages"] == [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello."},
                                {"role": "user", "content": "More"}]


def test_a_private_chat_asks_for_trusted_machines_only(page, pool_member):
    pool_member.replies = [[("say", "Sure.")]]
    open_member(page, pool_member)
    page.get_by_label("Your message").fill("Something for the team only")
    page.get_by_label("Private chat").check()
    page.get_by_role("button", name="Send").click()
    expect(page.locator(".msg.assistant .answer")).to_have_text("Sure.")
    assert [body.get("private") for path, body, _ in pool_member.posts if path.endswith("completions")] == [True]
    expect(page.get_by_label("Private chat")).to_be_checked()


def test_chat_says_when_a_reply_fails_and_gives_the_question_back(page, pool_member):
    page.allowed_errors.append("503")
    pool_member.replies = [[("refuse", "No line is ready yet")], [("say", "Half"), ("cut",)]]
    open_member(page, pool_member)
    say(page, "Hi")
    expect(page.locator(".msg.assistant .note")).to_have_text("No line is ready yet")
    expect(page.get_by_label("Your message")).to_have_value("Hi")
    page.get_by_role("button", name="Send").click()
    expect(page.locator(".msg.assistant .note").nth(1)).to_have_text("The reply was cut off.")
    assert pool_member.called("/v1/chat/completions")[1]["messages"] == [{"role": "user", "content": "Hi"}]


def test_chat_waits_for_a_model_and_keeps_what_was_typed(page, pool_member):
    pool_member.state["model"] = None
    open_member(page, pool_member)
    expect(page.get_by_text("The manager hasn't chosen a model yet")).to_be_visible()
    expect(page.get_by_role("button", name="Send")).to_be_disabled()
    page.get_by_label("Your message").fill("half typed")
    pool_member.state["manager_online"] = False
    expect(page.locator("#chat")).to_be_hidden()
    pool_member.state["manager_online"] = True
    expect(page.get_by_label("Your message")).to_have_value("half typed")


def test_stop_ends_the_reply_and_keeps_what_arrived(page, pool_member):
    pool_member.replies = [[("say", "Partly "), ("wait", 20), ("say", "never")], [("say", "ok")]]
    open_member(page, pool_member)
    say(page, "Hi")
    expect(page.locator(".msg.assistant .answer")).to_have_text("Partly")
    page.get_by_role("button", name="Stop").click()
    expect(page.get_by_text("You stopped this reply.")).to_be_visible()
    expect(page.get_by_role("button", name="Send")).to_be_visible()
    assert pool_member.stopped.wait(3), "the server was not hung up on"
    say(page, "More")
    expect(page.locator(".msg.assistant .answer").nth(1)).to_have_text("ok")
    assert [m["content"] for m in pool_member.called("/v1/chat/completions")[1]["messages"]] == ["Hi", "Partly ", "More"]


def test_new_chat_forgets_the_old_one(page, pool_member):
    pool_member.replies = [[("say", "old"), ("wait", 20)], [("say", "fresh")]]
    open_member(page, pool_member)
    say(page, "Hi")
    expect(page.locator(".msg.assistant .answer")).to_have_text("old")
    page.get_by_role("button", name="New chat").click()
    expect(page.locator(".msg")).to_have_count(0)
    expect(page.get_by_label("Your message")).to_have_value("")
    say(page, "Again")
    expect(page.locator(".msg.assistant .answer")).to_have_text("fresh")
    assert pool_member.called("/v1/chat/completions")[1]["messages"] == [{"role": "user", "content": "Again"}]


def test_thinking_is_kept_folded_away_from_the_answer(page, pool_member):
    pool_member.replies = [[("think", "Let me "), ("think", "see."), ("say", "Four.")], [("say", "ok")]]
    open_member(page, pool_member)
    say(page, "2+2?")
    reply = page.locator(".msg.assistant")
    expect(reply.locator(".answer")).to_have_text("Four.")
    expect(reply.get_by_text("Let me see.")).to_be_hidden()
    reply.get_by_text("Thinking").click()
    expect(reply.get_by_text("Let me see.")).to_be_visible()
    say(page, "Again")
    expect(page.locator(".msg.assistant").nth(1).locator(".think")).to_be_hidden()
    assert pool_member.called("/v1/chat/completions")[1]["messages"][1] == {"role": "assistant", "content": "Four."}


MARKDOWN = """## Plan
Some **bold**, *slanted* and `inline` words. See [the docs](https://example.com/a) or http://example.org/b.

- one
- two

3. three
4. four

> quoted

```python
if a < b:
    print("<b>")
```
"""


def reply_to(page, pool_member, text):
    pool_member.replies = [[("say", text[i:i + 7]) for i in range(0, len(text), 7)]]
    open_member(page, pool_member)
    say(page, "Hi")
    expect(page.locator("#announce")).to_have_text("Reply finished")
    return page.locator(".msg.assistant .answer")


def test_replies_are_shown_as_simple_markdown(page, pool_member):
    answer = reply_to(page, pool_member, MARKDOWN)
    expect(answer.locator("h4")).to_have_text("Plan")
    expect(answer.locator("strong")).to_have_text("bold")
    expect(answer.locator("em")).to_have_text("slanted")
    expect(answer.locator("p code")).to_have_text("inline")
    expect(answer.locator("ul li")).to_have_text(["one", "two"])
    expect(answer.locator("ol")).to_have_attribute("start", "3")
    expect(answer.locator("blockquote")).to_have_text("quoted")
    assert answer.locator("pre code").text_content() == 'if a < b:\n    print("<b>")'
    links = answer.locator("a")
    expect(links).to_have_count(2)
    expect(links.first).to_have_attribute("href", "https://example.com/a")
    expect(links.first).to_have_attribute("rel", "noopener noreferrer")
    expect(links.nth(1)).to_have_attribute("href", "http://example.org/b")


def test_model_output_cannot_run_anything_or_load_pictures(page, pool_member):
    nasty = (HOSTILE + "\n\n[click](javascript:alert) ![pic](https://example.com/x.png) [data](data:text/html,x)"
             "\n\n```\n</code></pre><img src=x onerror=window.pwned=3>\n```\n" + ">" * 3000 + "\n" + "*a " * 3000)
    asked = []
    page.on("request", lambda request: asked.append(request.url))
    answer = reply_to(page, pool_member, nasty)
    expect(answer).to_contain_text(HOSTILE)
    expect(answer).to_contain_text("[click](javascript:alert)")
    assert page.evaluate("window.pwned") is None
    assert page.locator("img, main script, iframe").count() == 0
    assert [a.get_attribute("href") for a in answer.locator("a").all()] == ["https://example.com/x.png"]
    assert all(url.startswith(pool_member.url) for url in asked)


def test_code_in_a_reply_can_be_copied(page, pool_member):
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    answer = reply_to(page, pool_member, "Run this:\n```sh\nls -la\necho hi\n```\nDone.")
    answer.get_by_role("button", name="Copy").click()
    expect(answer.get_by_role("button", name="Copied")).to_be_visible()
    assert page.evaluate("navigator.clipboard.readText()") == "ls -la\necho hi"


def test_a_long_pause_is_explained_calmly(page, pool_member):
    pool_member.replies = [[("comment", "waiting"), ("wait", 2.6), ("say", "Start "), ("wait", 2.6), ("say", "end.")]]
    open_member(page, pool_member)
    say(page, "Hi")
    pause = page.locator("#pause")
    expect(pause).to_be_hidden()
    expect(pause).to_have_text("Waiting for a line…")
    expect(pause).to_have_text("Moving your chat to another machine…")
    expect(page.locator(".msg.assistant .answer")).to_have_text("Start end.")
    expect(pause).to_be_hidden()
    expect(page.locator(".msg.assistant .note")).to_have_count(0)


def test_other_tools_are_given_the_local_address(page, pool_member):
    page.context.grant_permissions(["clipboard-read", "clipboard-write"])
    open_member(page, pool_member)
    page.get_by_text("Use it in other tools").click()
    address = f"http://127.0.0.1:{pool_member.port}/v1"
    expect(page.locator("#address")).to_have_text(address)
    page.get_by_role("button", name="Copy address").click()
    expect(page.get_by_role("button", name="Copied")).to_be_visible()
    assert page.evaluate("navigator.clipboard.readText()") == address


LONG_REPLY = ("Here is a plan.\n\n- Keep it short\n- **Measure** first\n\n```python\n" + "value = compute(" + "x" * 160
              + ")\n```\nSee https://example.com/" + "a" * 120)


def test_member_fits_narrow_and_wide_screens(page, pool_member):
    pool_member.state.update(warn="On battery", pool="Priyanka's very long named research lab pool")
    pool_member.replies = [[("think", "Hmm."), ("say", LONG_REPLY)]]
    open_member(page, pool_member)
    say(page, "Please " + "z" * 150)
    expect(page.locator("#announce")).to_have_text("Reply finished")
    page.get_by_text("Use it in other tools").click()
    assert_no_sideways_scroll(page)
    assert_big_targets(page)
    pool_member.state["status"] = "pending"
    expect(page.locator("#pane-pending")).to_be_visible()
    assert_no_sideways_scroll(page)


def test_member_treats_every_name_as_plain_text(page, pool_member):
    pool_member.state.update(pool=HOSTILE, name=HOSTILE, summary=HOSTILE, warn=HOSTILE, code=HOSTILE,
                             model={"name": HOSTILE, "state": "ready"})
    open_member(page, pool_member)
    expect(page.locator("#strip")).to_contain_text(HOSTILE)
    assert page.evaluate("window.pwned") is None
    assert page.locator("img, main script").count() == 0
    assert_no_sideways_scroll(page)


def test_member_recovers_after_the_app_was_away_and_keeps_typing(page, pool_member):
    page.allowed_errors += ["Failed to load resource", "ERR_CONNECTION"]
    open_member(page, pool_member)
    box = page.get_by_label("Your message")
    box.fill("a long thought")
    box.focus()
    pool_member.stop()
    expect(page.locator("#away")).to_be_visible()
    pool_member.start()
    expect(page.locator("#away")).to_be_hidden()
    expect(box).to_have_value("a long thought")
    expect(box).to_be_focused()


def test_member_can_chat_with_the_keyboard(page, pool_member):
    pool_member.replies = [[("say", "Partly"), ("wait", 20)]]
    open_member(page, pool_member)
    box = page.get_by_label("Your message")
    box.fill("line one")
    box.press("Shift+Enter")
    box.press_sequentially("line two")
    page.keyboard.press("Tab")
    expect(page.get_by_role("button", name="Send")).to_be_focused()
    page.keyboard.press("Enter")
    stop = page.get_by_role("button", name="Stop")
    expect(stop).to_be_focused()
    assert stop.evaluate("e => getComputedStyle(e).outlineStyle") == "solid"
    page.keyboard.press("Enter")
    expect(box).to_be_focused()
    assert pool_member.called("/v1/chat/completions")[0]["messages"][0]["content"] == "line one\nline two"
