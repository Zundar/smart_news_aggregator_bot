import asyncio

from services.rsshub_manager import rsshub_manager


async def test_rsshub_manager() -> None:
    print("--- Testing RSSHub Manager (Categorized) ---")

    # Check initial order
    urls_tw = rsshub_manager.get_ordered_urls("twitter")
    urls_tg = rsshub_manager.get_ordered_urls("telegram")
    print(f"Twitter initial order (first 3): {urls_tw[:3]}")
    print(f"Telegram initial order (first 3): {urls_tg[:3]}")

    # Simulate success for Twitter
    success_url = urls_tw[1]
    rsshub_manager.mark_success("twitter", success_url)
    print(f"\nMarked {success_url} as SUCCESS for Twitter")

    new_urls_tw = rsshub_manager.get_ordered_urls("twitter")
    new_urls_tg = rsshub_manager.get_ordered_urls("telegram")

    print(f"Twitter new order (first): {new_urls_tw[0]} (Should be {success_url})")
    print(f"Telegram order (first): {new_urls_tg[0]} (Should still be {urls_tg[0]})")

    # Simulate failure and exclusion
    fail_url = new_urls_tw[1]
    print(f"\nFailing {fail_url} 3 times for Twitter...")
    for _ in range(3):
        rsshub_manager.mark_failure("twitter", fail_url)

    final_urls_tw = rsshub_manager.get_ordered_urls("twitter")
    print(f"Twitter available urls count: {len(final_urls_tw)}")
    print(f"Is {fail_url} in Twitter list? {'Yes' if fail_url in final_urls_tw else 'No'}")

    final_urls_tg = rsshub_manager.get_ordered_urls("telegram")
    print(
        f"Is {fail_url} in Telegram list? {'Yes' if fail_url in final_urls_tg else 'No'} (Should be Yes)"
    )

    # Check UA rotation
    uas = [rsshub_manager.get_random_ua() for _ in range(5)]
    print(f"\nRandom User-Agents: {len(set(uas))} unique out of 5")


if __name__ == "__main__":
    asyncio.run(test_rsshub_manager())
