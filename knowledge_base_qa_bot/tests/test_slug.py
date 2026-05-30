from app.slug import to_anchor


def test_refund_timeline():
    assert to_anchor("Refund Timeline") == "refund-timeline"


def test_change_email_address():
    assert to_anchor("Change Email Address") == "change-email-address"


def test_lowercase():
    assert to_anchor("Hello World") == "hello-world"


def test_strips_punctuation():
    assert to_anchor("What's New?") == "whats-new"


def test_single_word():
    assert to_anchor("Shipping") == "shipping"
