"""The two web screens, driven in a real browser against the fake apps in fake_api.py."""
from __future__ import annotations

import re

import pytest

from fake_api import TOKEN, Manager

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
