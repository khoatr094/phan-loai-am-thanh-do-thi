"""Optional browser QA; requires Playwright and an installed Edge browser."""
import argparse
import json
from pathlib import Path
from playwright.sync_api import sync_playwright


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--url', default='http://127.0.0.1:7897')
    parser.add_argument('--audio', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    errors = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(channel='msedge', headless=True)
        page = browser.new_page(viewport={'width': 1440, 'height': 1100})
        page.on('pageerror', lambda error: errors.append(str(error)))
        page.goto(args.url, wait_until='domcontentloaded', timeout=60000)
        page.locator('#dashboard-banner').wait_for(timeout=60000)
        page.get_by_text('Âm thanh đơn', exact=True).click()
        page.locator('#audio-one input[type=file]').set_input_files(str(args.audio.resolve()))
        page.wait_for_function("document.querySelector('#filename-one input')?.value !== 'Chưa chọn tệp'", timeout=60000)
        page.locator('#predict-button').click()
        page.locator('#result-panel .model-result').wait_for(timeout=180000)
        result = page.locator('#result-panel').inner_text()
        assert 'BEATs' in result and 'true' not in result.lower(), result
        page.screenshot(path=str(args.output / 'GIAO_DIEN_WEB.png'), full_page=True)
        page.locator('#theme-toggle').click()
        page.screenshot(path=str(args.output / 'GIAO_DIEN_WEB_DOI_MAU.png'), full_page=True)
        assert not errors, errors
        report = {'browser': 'Microsoft Edge headless', 'url': args.url,
                  'upload_single_and_predict': 'passed', 'result': result,
                  'javascript_errors': errors, 'screenshots': 2}
        (args.output / 'KIEM_TRA_TRINH_DUYET.json').write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
        print(json.dumps(report, ensure_ascii=False, indent=2))
        browser.close()


if __name__ == '__main__':
    main()
