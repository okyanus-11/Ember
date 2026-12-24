# Optional Browser-Based Web UI

**Status:** Planned; not implemented.  
**Scope:** Optional local web client for Ember. This is a product goal, not a current capability or an MVP prerequisite.

## Purpose

Ember will offer an optional browser-based interface for people who prefer a graphical experience to the CLI. It will complement, not replace, the CLI and public HTTP API.

The interface is intended to provide a polished local workspace for chatting with loaded models, managing model files, configuring generation, and inspecting runtime health.

## Product and architecture requirements

- **Optional:** The inference engine and CLI must remain fully usable when the Web UI is not installed, enabled, or running.
- **Frontend:** Use standard HTML, CSS, and JavaScript for the initial implementation. Keep the frontend lightweight and avoid making a large frontend framework a requirement without a documented reason.
- **Local hosting:** Ember's local HTTP service should serve the static frontend assets and the API. The exact server implementation and asset packaging must be recorded in an ADR when the API architecture is selected.
- **API-only communication:** The browser client must communicate with Ember through documented, versioned public API endpoints. It must not implement model loading, tokenization, tensor operations, sampling, or inference itself.
- **No cloud dependency:** Core UI functionality must work against a local Ember process without a hosted service or account.
- **Consistent behavior:** UI operations must use the same runtime, model registry, validation, and error handling as CLI/API operations.
- **Capability honesty:** Do not display controls or claim features that the running Ember backend does not actually support.

## Planned experience

### Chat

- Select among models that Ember reports as available.
- Start and manage multiple conversations.
- Stream generated responses.
- Stop or cancel generation.
- Configure supported generation parameters.
- Display clear loading, error, and model-state information.

### Model library

- Browse locally available models.
- Inspect model metadata, architecture, format, quantization, and storage information when available.
- Search and download supported models through Ember's model-management API.
- Show download progress and failure details.
- Load, unload, and remove models through the same operations exposed by the API.

### Runtime and hardware dashboard

- Show loaded models, active sessions, and runtime health.
- Display available CPU, RAM, GPU, and VRAM information when the host backend can provide it.
- Show prompt-processing and generation metrics, including time to first token and token throughput, when measured.
- Display runtime logs and diagnostic information with appropriate redaction.

### Settings and API information

- Expose supported generation defaults and runtime settings.
- Explain local API status, address, and available endpoints.
- Provide links or embedded reference material for the documented API.
- Clearly distinguish settings that require a restart from settings that apply immediately.

## Launch and hosting experience

The intended user experience is to launch the UI from the local Ember process, for example:

```sh
ember serve --web
ember ui
```

These are proposed command names, not implemented commands. Final command semantics must be documented with the CLI design.

The target default address is a loopback address such as `http://127.0.0.1:<port>`. The UI must not expose itself to the local network or the internet by default.

## API and streaming

- Use REST endpoints for model discovery, model management, configuration, and runtime status.
- Use a documented streaming transport for generated output, such as Server-Sent Events or WebSockets. Select and document the transport as part of the API design.
- Keep API versioning and error formats consistent between browser and non-browser clients.
- The UI must handle disconnects, cancellation, timeouts, unsupported operations, and server restarts without silently losing state.

## Security and privacy

- Bind to localhost by default.
- Require explicit configuration before allowing remote access.
- Require authentication and appropriate origin/CSRF protections for remotely accessible deployments.
- Validate all server-side paths, model identifiers, and user-controlled inputs; never trust browser-side validation alone.
- Do not execute downloaded model content or model-provided code.
- Keep telemetry disabled by default and do not send prompts, model metadata, or diagnostics to third-party services.
- Redact secrets, API keys, and sensitive paths from logs and UI diagnostics.

## Acceptance criteria

The Web UI is not considered implemented until all applicable criteria are verified:

1. It can be enabled and launched independently of normal CLI use.
2. The core runtime and CLI continue to work with the Web UI disabled.
3. Static assets are served locally by Ember's HTTP service.
4. All model and inference operations go through Ember's documented public API.
5. Chat responses stream from the real Ember inference runtime.
6. Model actions and runtime status accurately reflect backend state.
7. Errors, cancellation, disconnects, and unsupported capabilities are handled visibly.
8. Default hosting is loopback-only; remote exposure requires explicit configuration and security controls.
9. Automated tests cover API integration, asset serving, streaming, and important failure paths.
10. Documentation explains installation, launch, configuration, security, and supported features.

## Delivery order

The Web UI depends on a stable runtime and HTTP API. Implement it after the API contract and core model/runtime operations are functional. It should be a dedicated roadmap milestone after the API milestone, not a detour from the first end-to-end CPU inference vertical slice.

A desktop-native GUI remains a separate, later possibility. The browser UI does not require a desktop application.
