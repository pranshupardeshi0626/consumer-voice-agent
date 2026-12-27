"""HTTP client used by Streamlit UI to call FastAPI (NO database imports allowed)."""

from __future__ import annotations

from typing import Any

import httpx

PAGE_LIMIT = 500  # The most the API returns at once


class APIError(RuntimeError):
    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


class ControlTowerClient:
    """Thin API client wrapping FastAPI endpoints with Bearer JWT auth."""

    def __init__(self, base_url: str, token: str | None = None, timeout: float = 15.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        return {"Authorization": f"Bearer {self.token}"}

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                resp = client.request(method, url, headers=self._headers(), **kwargs)
        except httpx.ReadTimeout as exc:
            raise APIError(
                504, "The server is still working. Check for the result before trying again."
            ) from exc
        if resp.status_code >= 400:
            try:
                detail = str(resp.json().get("detail", resp.text))
            except ValueError:
                detail = resp.text
            raise APIError(resp.status_code, detail)
        return resp.json()

    def login(self, email: str, password: str) -> dict[str, Any]:
        return self._request("POST", "/api/auth/login", json={"email": email, "password": password})

    def get_overview(self) -> dict[str, Any]:
        return self._request("GET", "/api/overview")

    def list_products(self) -> dict[str, Any]:
        return self._request("GET", "/api/products")

    def get_product(self, parent_asin: str) -> dict[str, Any]:
        return self._request("GET", f"/api/products/{parent_asin}")

    def compare_products(self, asins: list[str]) -> dict[str, Any]:
        return self._request("GET", "/api/compare", params={"asins": ",".join(asins)})

    def list_alerts(
        self,
        status: str | None = None,
        severity: str | None = None,
        hide_cold_start: bool = False,
    ) -> dict[str, Any]:
        params: dict[str, Any] = {"limit": PAGE_LIMIT}
        if status:
            params["status"] = status
        if severity:
            params["severity"] = severity
        if hide_cold_start:
            params["hide_cold_start"] = "true"
        return self._request("GET", "/api/alerts", params=params)

    def investigate_alert(self, alert_id: int) -> dict[str, Any]:
        return self._request("POST", f"/api/alerts/{alert_id}/investigate")

    def give_feedback(self, alert_id: int, verdict: str, comment: str) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/alerts/{alert_id}/feedback",
            json={"verdict": verdict, "comment": comment},
        )

    def import_csv(
        self, content: bytes, *, source: str, filename: str, dry_run: bool
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            "/api/imports",
            params={"source": source, "filename": filename[:200], "dry_run": dry_run},
            content=content,
        )

    def list_imports(self) -> dict[str, Any]:
        return self._request("GET", "/api/imports")

    def get_job(self, job_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/jobs/{job_id}")

    def list_investigations(self) -> dict[str, Any]:
        return self._request("GET", "/api/investigations", params={"limit": PAGE_LIMIT})

    def get_investigation(self, investigation_id: int) -> dict[str, Any]:
        return self._request("GET", f"/api/investigations/{investigation_id}")

    def submit_decision(
        self, investigation_id: int, decision: str, comment: str
    ) -> dict[str, Any]:
        return self._request(
            "POST",
            f"/api/investigations/{investigation_id}/decisions",
            json={"decision": decision, "comment": comment},
        )

    def create_ticket(self, *, approval_id: int) -> dict[str, Any]:
        return self._request("POST", "/api/tickets", json={"approval_id": approval_id})

    def list_tickets(self) -> dict[str, Any]:
        return self._request("GET", "/api/tickets", params={"limit": PAGE_LIMIT})

    def list_approvals(self) -> dict[str, Any]:
        return self._request("GET", "/api/approvals", params={"limit": PAGE_LIMIT})

    def list_briefs(self) -> dict[str, Any]:
        return self._request("GET", "/api/briefs", params={"limit": PAGE_LIMIT})

    def get_quality(self) -> dict[str, Any]:
        return self._request("GET", "/api/quality")
