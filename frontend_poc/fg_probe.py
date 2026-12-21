"""Huawei Cloud FunctionGraph / APIG probe for the frontend PoC (never packed into zip).

Credentials are read at runtime from the CSV path passed via `--credentials` (or
`FG_CREDENTIALS_CSV`); no AK/SK is embedded, printed, or written to disk. Only the
account user name and masked AK are shown. This script never creates paid APIG
dedicated instances, ECS/ELB/NAT resources, or APIG triggers.

Usage examples:
  python frontend_poc/fg_probe.py inspect
  python frontend_poc/fg_probe.py create
  python frontend_poc/fg_probe.py invoke
  python frontend_poc/fg_probe.py url-show
  python frontend_poc/fg_probe.py url-create --auth-type IAM
  python frontend_poc/fg_probe.py url-delete
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CREDENTIALS = REPO_ROOT / "各种API-KEY" / "credentials.csv"
DEFAULT_ZIP = Path(__file__).resolve().parent / "dist" / "agentarts-rag-frontend-poc.zip"
DEFAULT_REGION = "cn-southwest-2"
DEFAULT_TARGET = "poc-rag-frontend-test"


def _disable_proxy_env() -> None:
    """Huawei Cloud China endpoints should be reached directly, not via local proxy."""
    os.environ["NO_PROXY"] = "*"
    for name in (
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        os.environ.pop(name, None)


def load_credentials(csv_path: Path) -> tuple[str, str, str]:
    if not csv_path.is_file():
        raise FileNotFoundError(f"Credentials CSV not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("Credentials CSV has no data rows")
    row = rows[0]
    user_name = (row.get("User Name") or "").strip()
    ak = (row.get("Access Key Id") or "").strip()
    sk = (row.get("Secret Access Key") or "").strip()
    if not ak or not sk:
        raise ValueError("Credentials CSV is missing Access Key Id / Secret Access Key")
    return user_name, ak, sk


def mask_ak(ak: str) -> str:
    if len(ak) <= 6:
        return "****"
    return f"{ak[:4]}****{ak[-2:]}"


def _sdk_imports() -> tuple[Any, ...]:
    try:
        from huaweicloudsdkcore.auth.credentials import BasicCredentials
        from huaweicloudsdkfunctiongraph.v2 import (
            CreateFunctionRequest,
            CreateFunctionRequestBody,
            FuncCode,
            FunctionGraphClient,
            InvokeFunctionRequest,
            ListFunctionsRequest,
            ListFunctionTriggersRequest,
            ShowFunctionConfigRequest,
        )
        from huaweicloudsdkiam.v3 import IamClient, KeystoneListProjectsRequest
    except ImportError as exc:  # pragma: no cover - dependency check at runtime
        raise SystemExit(
            "Missing Huawei Cloud SDK. Install huaweicloudsdkcore, "
            "huaweicloudsdkfunctiongraph and huaweicloudsdkiam in a temporary venv."
        ) from exc
    return (
        BasicCredentials,
        CreateFunctionRequest,
        CreateFunctionRequestBody,
        FuncCode,
        FunctionGraphClient,
        InvokeFunctionRequest,
        ListFunctionsRequest,
        ListFunctionTriggersRequest,
        ShowFunctionConfigRequest,
        IamClient,
        KeystoneListProjectsRequest,
    )


class ProbeContext:
    def __init__(self, csv_path: Path, region: str) -> None:
        _disable_proxy_env()
        (
            self.BasicCredentials,
            self.CreateFunctionRequest,
            self.CreateFunctionRequestBody,
            self.FuncCode,
            self.FunctionGraphClient,
            self.InvokeFunctionRequest,
            self.ListFunctionsRequest,
            self.ListFunctionTriggersRequest,
            self.ShowFunctionConfigRequest,
            self.IamClient,
            self.KeystoneListProjectsRequest,
        ) = _sdk_imports()
        self.user_name, self.ak, self.sk = load_credentials(csv_path)
        self.region = region
        self.fg_endpoint = f"https://functiongraph.{region}.myhuaweicloud.com"
        self.iam_endpoint = f"https://iam.{region}.myhuaweicloud.com"
        self.apig_endpoint = f"https://apig.{region}.myhuaweicloud.com"
        self.project_id = self._resolve_project_id()
        creds = self.BasicCredentials(self.ak, self.sk, self.project_id)
        self.fg = self.FunctionGraphClient.new_builder().with_credentials(creds).with_endpoint(
            self.fg_endpoint
        ).build()

    def _resolve_project_id(self) -> str:
        creds = self.BasicCredentials(self.ak, self.sk)
        iam = self.IamClient.new_builder().with_credentials(creds).with_endpoint(
            self.iam_endpoint
        ).build()
        resp = iam.keystone_list_projects(self.KeystoneListProjectsRequest(name=self.region))
        projects = getattr(resp, "projects", None) or []
        if not projects:
            raise RuntimeError(f"No IAM project found for region {self.region}")
        return str(projects[0].id)

    def raw_request(
        self,
        method: str,
        resource_path: str,
        *,
        request_body: Any = None,
        query_params: list[tuple[str, str]] | None = None,
        header_params: dict[str, str] | None = None,
        path_params: dict[str, str] | None = None,
    ) -> tuple[int, bytes, dict[str, Any]]:
        """Signed raw HTTP call for APIs missing from SDK 3.1.227 (e.g. runtimetypes)."""
        headers = {"Content-Type": "application/json"}
        if header_params:
            headers.update(header_params)
        merged_path_params = {"project_id": self.project_id}
        if path_params:
            merged_path_params.update(path_params)
        future = self.fg.build_future_request(
            method=method,
            resource_path=resource_path,
            path_params=merged_path_params,
            query_params=query_params or [],
            header_params=headers,
            request_body=request_body,
            post_params={},
            cname=None,
            response_type=None,
            collection_formats={},
            progress_callback=None,
        )
        response = self.fg._http_client.do_request_sync(future.result())
        raw_content = response.content
        content = raw_content if isinstance(raw_content, bytes) else raw_content.encode()
        try:
            parsed = response.json()
        except Exception:  # noqa: BLE001 - non-JSON response body
            parsed = {}
        return int(response.status_code), content, parsed if isinstance(parsed, dict) else {}

    def list_functions(self) -> list[Any]:
        resp = self.fg.list_functions(self.ListFunctionsRequest(maxitems="400"))
        return list(getattr(resp, "functions", None) or [])

    def find_function(self, name: str) -> Any | None:
        for fn in self.list_functions():
            if getattr(fn, "func_name", None) == name:
                return fn
        return None


def _print_account(ctx: ProbeContext) -> None:
    print(
        f"account user={ctx.user_name} ak={mask_ak(ctx.ak)} region={ctx.region} "
        f"project_id={ctx.project_id}"
    )


def _fn_summary(fn: Any) -> dict[str, Any]:
    return {
        "func_name": getattr(fn, "func_name", None),
        "func_urn": getattr(fn, "func_urn", None),
        "runtime": getattr(fn, "runtime", None),
        "type": getattr(fn, "type", None),
        "handler": getattr(fn, "handler", None),
        "memory_size": getattr(fn, "memory_size", None),
        "timeout": getattr(fn, "timeout", None),
        "code_type": getattr(fn, "code_type", None),
        "code_size": getattr(fn, "code_size", None),
        "status": getattr(fn, "status", None),
        "last_modified": getattr(fn, "last_modified", None),
        "user_data": getattr(fn, "user_data", None),
    }


def cmd_inspect(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    print("\n== FunctionGraph functions ==")
    functions = ctx.list_functions()
    print(f"count={len(functions)}")
    for fn in functions:
        print(json.dumps(_fn_summary(fn), ensure_ascii=False))

    print("\n== Available runtimes (GET /v2/{project_id}/fgs/runtimetypes) ==")
    try:
        status, content, _data = ctx.raw_request(
            "GET", "/v2/{project_id}/fgs/runtimetypes"
        )
        print(f"http_status={status}")
        try:
            runtimes = json.loads(content.decode("utf-8"))
        except Exception:  # noqa: BLE001
            runtimes = []
        print(f"runtime_count={len(runtimes) if isinstance(runtimes, list) else 0}")
        if isinstance(runtimes, list):
            print("types=" + ", ".join(str(r.get("type")) for r in runtimes if isinstance(r, dict)))
    except Exception as exc:  # noqa: BLE001
        print(f"runtime query failed: {type(exc).__name__}: {str(exc)[:300]}")

    print("\n== Trigger types (GET /v2/{project_id}/fgs/triggertypes) ==")
    try:
        status, content, _ = ctx.raw_request("GET", "/v2/{project_id}/fgs/triggertypes")
        print(f"http_status={status} body={content.decode('utf-8', 'replace')[:500]}")
    except Exception as exc:  # noqa: BLE001
        print(f"triggertypes query failed: {type(exc).__name__}: {str(exc)[:300]}")

    print("\n== APIG dedicated instances ==")
    try:
        from huaweicloudsdkapig.v2 import ApigClient, ListInstancesV2Request

        creds = ctx.BasicCredentials(ctx.ak, ctx.sk, ctx.project_id)
        apig = ApigClient.new_builder().with_credentials(creds).with_endpoint(
            ctx.apig_endpoint
        ).build()
        resp = apig.list_instances_v2(ListInstancesV2Request(limit=500))
        instances = getattr(resp, "instances", None) or []
        print(f"count={len(instances)} total={getattr(resp, 'total', None)}")
        for inst in instances:
            as_dict = getattr(inst, "to_dict", lambda: {})() or {}
            print(json.dumps(as_dict, ensure_ascii=False)[:800])
    except Exception as exc:  # noqa: BLE001
        print(f"APIG instances query failed: {type(exc).__name__}: {str(exc)[:300]}")

    print("-- APIG shared edition legacy API probe (GET /v1.0/apigw/api-groups) --")
    try:
        from huaweicloudsdkapig.v2 import ApigClient

        creds = ctx.BasicCredentials(ctx.ak, ctx.sk, ctx.project_id)
        apig = ApigClient.new_builder().with_credentials(creds).with_endpoint(
            ctx.apig_endpoint
        ).build()
        future = apig.build_future_request(
            method="GET",
            resource_path="/v1.0/apigw/api-groups",
            path_params={},
            query_params=[("page_size", "10"), ("page_no", "1")],
            header_params={"Content-Type": "application/json"},
            request_body=None,
            post_params={},
            cname=None,
            response_type=None,
            collection_formats={},
            progress_callback=None,
        )
        raw_resp = apig._http_client.do_request_sync(future.result())
        print(f"shared_groups_http_status={raw_resp.status_code} body={raw_resp.text[:400]}")
    except Exception as exc:  # noqa: BLE001
        print(
            "shared probe result:",
            getattr(exc, "status_code", ""),
            getattr(exc, "error_code", type(exc).__name__),
            str(getattr(exc, "error_msg", exc))[:300],
        )

    target = ctx.find_function(args.target)
    if target is not None:
        print(f"\n== Triggers for {args.target} ==")
        try:
            tr = ctx.fg.list_function_triggers(
                ctx.ListFunctionTriggersRequest(function_urn=target.func_urn)
            )
            print(json.dumps(getattr(tr, "to_dict", lambda: {})() or {}, ensure_ascii=False)[:1200])
        except Exception as exc:  # noqa: BLE001
            print(f"triggers query failed: {type(exc).__name__}: {str(exc)[:300]}")
    return 0


def cmd_create(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    existing = ctx.find_function(args.target)
    if existing is not None:
        print("function already exists:")
        print(json.dumps(_fn_summary(existing), ensure_ascii=False))
        return 0

    zip_path = Path(args.zip)
    if not zip_path.is_file():
        raise SystemExit(
            f"zip not found: {zip_path} (run python frontend_poc/build_fg_zip.py first)"
        )
    zip_bytes = zip_path.read_bytes()
    body = ctx.CreateFunctionRequestBody(
        func_name=args.target,
        package="default",
        runtime="http",
        timeout=30,
        handler="bootstrap",
        memory_size=256,
        code_type="zip",
        code_filename=zip_path.name,
        func_code=ctx.FuncCode(file=base64.b64encode(zip_bytes).decode("ascii")),
        user_data=json.dumps({"DEMO_MOCK_FALLBACK": "1"}),
        description="AgentArts RAG frontend PoC HTTP function (mock demo only)",
        type="v2",
    )
    try:
        resp = ctx.fg.create_function(ctx.CreateFunctionRequest(body=body))
    except Exception as exc:  # noqa: BLE001
        print(
            "create failed:",
            type(exc).__name__,
            getattr(exc, "status_code", ""),
            getattr(exc, "error_code", ""),
            str(getattr(exc, "error_msg", exc))[:800],
        )
        return 1
    print("create ok:")
    print(json.dumps(_fn_summary(resp), ensure_ascii=False))
    return 0


def _normalize_invoke_result(result: Any) -> Any:
    if isinstance(result, str):
        try:
            return json.loads(result)
        except Exception:  # noqa: BLE001
            return result
    if hasattr(result, "to_dict"):
        return result.to_dict()
    return result


def cmd_invoke(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    fn = ctx.find_function(args.target)
    if fn is None:
        print(f"function not found: {args.target}")
        return 1
    urn = fn.func_urn
    print(f"invoking urn={urn}")

    def http_event(path: str) -> dict[str, Any]:
        return {
            "body": "",
            "requestContext": {
                "apiId": "poc-sync-test",
                "requestId": f"poc-{int(time.time() * 1000)}",
                "stage": "RELEASE",
            },
            "queryStringParameters": {},
            "httpMethod": "GET",
            "pathParameters": {},
            "headers": {
                "accept": "application/json",
                "host": "poc.local",
                "user-agent": "fg-probe/1.0",
            },
            "path": path,
            "isBase64Encoded": False,
        }

    all_ok = True
    for path in ("/", "/healthz"):
        print(f"\n-- sync invoke GET {path} --")
        t0 = time.perf_counter()
        try:
            req = ctx.InvokeFunctionRequest(
                function_urn=urn,
                x_cff_request_version="v1",
                x_cff_log_type="tail",
                body=http_event(path),
            )
            resp = ctx.fg.invoke_function(req)
        except Exception as exc:  # noqa: BLE001
            all_ok = False
            print(
                "invoke failed:",
                type(exc).__name__,
                getattr(exc, "status_code", ""),
                getattr(exc, "error_code", ""),
                str(getattr(exc, "error_msg", exc))[:800],
            )
            continue
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        raw_result = getattr(resp, "result", None)
        result = _normalize_invoke_result(raw_result)
        status = getattr(resp, "status", None)
        request_id = getattr(resp, "request_id", None) or getattr(resp, "x_cff_request_id", None)
        if isinstance(result, dict):
            status_code = result.get("statusCode")
            body_text = result.get("body")
            is_b64 = result.get("isBase64Encoded")
            headers = result.get("headers")
        else:
            status_code = None
            body_text = result
            is_b64 = None
            headers = None
        print(
            f"elapsed_ms={elapsed_ms} outer_status={status} statusCode={status_code} "
            f"isBase64Encoded={is_b64} request_id={request_id}"
        )
        print(f"headers={json.dumps(headers, ensure_ascii=False)[:400] if headers else headers}")
        preview = body_text
        if is_b64 and isinstance(preview, str):
            try:
                preview = base64.b64decode(preview).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                pass
        preview_text = (
            preview
            if isinstance(preview, str)
            else json.dumps(preview, ensure_ascii=False)
        )
        print(f"body_preview={(preview_text or '')[:600]}")
        if status_code != 200:
            all_ok = False
        log = getattr(resp, "log", None)
        if log:
            try:
                decoded_log = base64.b64decode(log).decode("utf-8", "replace")
            except Exception:  # noqa: BLE001
                decoded_log = str(log)
            print(f"tail_log={decoded_log[:800]}")
    print(f"\nall_http_200={all_ok}")
    return 0 if all_ok else 2


def cmd_url_show(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    fn = ctx.find_function(args.target)
    if fn is None:
        print(f"function not found: {args.target}")
        return 1
    try:
        status, content, _data = ctx.raw_request(
            "GET",
            "/v2/{project_id}/fgs/functions/{function_urn}/function-url",
            path_params={"function_urn": fn.func_urn},
        )
    except Exception as exc:  # noqa: BLE001
        print(
            "show function url failed:",
            getattr(exc, "status_code", ""),
            getattr(exc, "error_code", ""),
            str(getattr(exc, "error_msg", exc))[:600],
        )
        return 1
    body_text = content.decode("utf-8", "replace")[:800]
    print(f"show function url http_status={status} body={body_text}")
    return 0


def cmd_url_create(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    fn = ctx.find_function(args.target)
    if fn is None:
        print(f"function not found: {args.target}")
        return 1
    body = {"auth_type": args.auth_type, "cors": {"is_cors": False}}
    resource_path = "/v2/{project_id}/fgs/functions/{function_urn}/function-url"
    try:
        status, content, _ = ctx.raw_request(
            "POST",
            resource_path,
            request_body=body,
            path_params={"function_urn": fn.func_urn},
        )
    except Exception as exc:  # noqa: BLE001
        print(f"create function url failed: {type(exc).__name__}: {str(exc)[:600]}")
        return 1
    body_text = content.decode("utf-8", "replace")[:800]
    print(f"create function url http_status={status} body={body_text}")
    return 0 if status == 200 else 1


def cmd_url_delete(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    fn = ctx.find_function(args.target)
    if fn is None:
        print(f"function not found: {args.target}")
        return 1
    resource_path = "/v2/{project_id}/fgs/functions/{function_urn}/function-url"
    status, content, _ = ctx.raw_request(
        "DELETE", resource_path, path_params={"function_urn": fn.func_urn}
    )
    body_text = content.decode("utf-8", "replace")[:500]
    print(f"delete function url http_status={status} body={body_text}")
    return 0 if status == 200 else 1


def cmd_delete(ctx: ProbeContext, args: argparse.Namespace) -> int:
    _print_account(ctx)
    fn = ctx.find_function(args.target)
    if fn is None:
        print(f"function not found: {args.target}")
        return 0
    from huaweicloudsdkfunctiongraph.v2 import DeleteFunctionRequest

    ctx.fg.delete_function(DeleteFunctionRequest(function_urn=fn.func_urn))
    print(f"deleted function {args.target} ({fn.func_urn})")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--credentials",
        default=os.getenv("FG_CREDENTIALS_CSV") or str(DEFAULT_CREDENTIALS),
        help="CSV path with your-org AK/SK (read at runtime; never printed)",
    )
    parser.add_argument("--region", default=DEFAULT_REGION)
    parser.add_argument("--target", default=DEFAULT_TARGET)
    parser.add_argument("--zip", default=str(DEFAULT_ZIP))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("inspect")
    sub.add_parser("create")
    sub.add_parser("invoke")
    sub.add_parser("url-show")
    url_create = sub.add_parser("url-create")
    url_create.add_argument("--auth-type", default="IAM")
    sub.add_parser("url-delete")
    sub.add_parser("delete")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    ctx = ProbeContext(Path(args.credentials), args.region)
    handlers = {
        "inspect": cmd_inspect,
        "create": cmd_create,
        "invoke": cmd_invoke,
        "url-show": cmd_url_show,
        "url-create": cmd_url_create,
        "url-delete": cmd_url_delete,
        "delete": cmd_delete,
    }
    return int(handlers[args.command](ctx, args))


if __name__ == "__main__":
    sys.exit(main())
