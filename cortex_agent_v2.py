import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd
import requests
import sseclient
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from urllib.parse import urlparse

# Load environment variables from .env file
load_dotenv('.env')

from models import (
    ChartEventData,
    DataAgentRunRequest,
    ErrorEventData,
    Message,
    MessageContentItem,
    StatusEventData,
    TableEventData,
    TextContentItem,
    TextDeltaEventData,
    ThinkingDeltaEventData,
    ThinkingEventData,
    ToolResultEventData,
    ToolUseEventData,
)
from models import (
    Annotation,
    CortexSearchCitation,
    WebSearchCitation,
    ResponseTextAnnotationEventData,
)

# Import thread manager
from models.thread_manager import clear_chat_session
from models.db_manager import get_sf_connection, save_thread_info, load_conversation_context, get_user_threads

session = get_sf_connection()

# Helper to deduplicate citation dictionaries across streaming and final assembly
def _dedup_citation_list(cites: list[dict]) -> list[dict]:
    seen = set()
    unique: list[dict] = []
    for c in cites or []:
        key = (
            c.get('link'),
            c.get('title'),
            c.get('snippet'),
            c.get('type'),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(c)
    return unique

def generate_presigned_url(doc_title: str, session) -> str:
    """
    Generate a presigned URL for a Snowflake stage file using doc_title.
    
    Args:
        doc_title: The document title/path (e.g., 'UNSTRUCTURED_DATA/Abstracts/Cardio/filename.pdf')
        session: Active Snowflake session
        
    Returns:
        Presigned URL string, or the original doc_title if generation fails
    """
    try:
        if not doc_title or not isinstance(doc_title, str):
            return doc_title or ''
        
        # Extract stage name from environment or use default
        stage_name = os.getenv("SNOWFLAKE_STAGE", "CORTEX_AGENT")
        stage_path = f'@{stage_name}'
        
        # Use doc_title as the file path on stage
        file_path_on_stage = doc_title.strip()
        
        # Generate presigned URL using Snowflake function
        query = f"SELECT get_presigned_url('{stage_path}', '{file_path_on_stage}', 600) AS presigned_url"
        result = session.sql(query).collect()
        
        if result and len(result) > 0:
            presigned_url = result[0]['PRESIGNED_URL']
            return presigned_url
        else:
            # Fallback to original if no result
            return doc_title
    except Exception as e:
        # Fallback to original doc_title on error
        print(f"Error generating presigned URL for {doc_title}: {e}")
        return doc_title

PAT = session.sql("CALL HEMA.HEMA_CDS_HEOR.GET_HEMA_SNOWFLAKE_SECRET('HEMA_CHATBOT_TOKEN_DEV');").collect()[0][0]
HOST = os.getenv("CORTEX_AGENT_DEMO_HOST")
DATABASE = os.getenv("CORTEX_AGENT_DEMO_DATABASE", "SNOWFLAKE_INTELLIGENCE")
SCHEMA = os.getenv("CORTEX_AGENT_DEMO_SCHEMA", "AGENTS")
AGENT = os.getenv("CORTEX_AGENT_DEMO_AGENT")

def _prepare_vegalite_spec(spec: dict) -> dict:
    """Ensure the Vega-Lite spec renders well in Streamlit.

    - Sets a dynamic height for bar charts to prevent collapsing.
    - Ensures autosize is configured to fit the container.
    - Prevents label truncation by setting labelLimit to 0 for all axes.
    - Adds padding between axis titles and labels to prevent overlap.
    """
    if not isinstance(spec, dict):
        return spec

    # Prevent label truncation and add title padding
    if "encoding" in spec:
        for channel in spec["encoding"].values():
            if "axis" in channel and isinstance(channel["axis"], dict):
                channel["axis"]["labelLimit"] = 0
                channel["axis"]["titlePadding"] = 10  # Add padding
            elif "axis" not in channel:
                # Ensure axis is created if it doesn't exist
                channel["axis"] = {"labelLimit": 0, "titlePadding": 10}

    # Set a dynamic height if not provided, especially for bar charts
    if "height" not in spec:
        height = 400  # Default height
        try:
            # For bar charts with a categorical Y-axis, calculate height based on the number of bars
            if spec.get("mark") == "bar" and "y" in spec.get("encoding", {}):
                y_encoding = spec["encoding"]["y"]
                if y_encoding.get("type") in ("nominal", "ordinal"):
                    num_categories = len(
                        set(d[y_encoding["field"]] for d in spec["data"]["values"])
                    )
                    if num_categories > 0:
                        # Adjust height based on the number of categories
                        height = max(200, min(30 * num_categories, 800))
        except (KeyError, TypeError):
            pass  # Fallback to default height on any error
        spec["height"] = height

    # Ensure autosize is set to fit the container, which works with Streamlit's use_container_width
    spec.setdefault("autosize", {"type": "fit", "contains": "padding"})

    return spec

def copy_button(text: str, button_id: str, label: str = "📋 Copy"):
    """
    Create a copy-to-clipboard button using JavaScript with proper vertical alignment
    """
    # Escape special characters outside the f-string
    escaped_text = text.replace('`', '\\`').replace('$', '\\$').replace('\\', '\\\\').replace('\n', '\\n').replace('"', '\\"')
    
    button_html = f"""
    <div style="display: flex; align-items: start; justify-content: right; height: 100%;">
        <button onclick="copyToClipboard_{button_id}()" style="
            background-color: transparent;
            border: 1px solid #ccc;
            border-radius: 4px;
            padding: 4px 8px;
            cursor: pointer;
            font-size: 12px;
            color: #555;
            display: inline-flex;
            align-items: start;
            white-space: nowrap;
        " onmouseover="this.style.backgroundColor='#f0f0f0'" onmouseout="this.style.backgroundColor='transparent'">
            {label}
        </button>
    </div>
    <script>
    function copyToClipboard_{button_id}() {{
        const text = `{escaped_text}`;
        navigator.clipboard.writeText(text).then(function() {{
            console.log('Text copied to clipboard');
        }}, function(err) {{
            console.error('Could not copy text: ', err);
        }});
    }}
    </script>
    """
    components.html(button_html, height=40)

def agent_run() -> requests.Response:
    """Calls the REST API and returns a streaming client."""
    # Check if we have an active thread for thread-based conversation
    if hasattr(st.session_state, 'current_thread_id') and st.session_state.current_thread_id:
        # Thread-based conversation - only send current message (server maintains context with correct parent_message_id)
        request_body = DataAgentRunRequest(
            thread_id=st.session_state.current_thread_id,
            parent_message_id=st.session_state.parent_message_id,
            messages=[st.session_state.messages[-1]],  # Only the latest message
        )
    else:
        # Original behavior - send all messages
        request_body = DataAgentRunRequest(
            model="claude-4-sonnet",
            messages=st.session_state.messages,
        )
    
    # Debug: Print the constructed URL
    url = f"https://{HOST}/api/v2/databases/{DATABASE}/schemas/{SCHEMA}/agents/{AGENT}:run"

    # Debug: Print the payload being sent
    payload_json = request_body.to_json()
    print(f"DEBUG - Sending payload: {payload_json}")

    # Log all payloads to file for comparison analysis
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    thread_info = f"thread_{st.session_state.current_thread_id}" if hasattr(st.session_state, 'current_thread_id') and st.session_state.current_thread_id else "no_thread"
    log_filename = f"payload_log_{thread_info}_{timestamp}.txt"

    try:
        with open(log_filename, 'w', encoding='utf-8') as f:
            f.write(f"=== PAYLOAD LOG ===\n")
            f.write(f"Timestamp: {datetime.datetime.now()}\n")
            f.write(f"Thread ID: {getattr(st.session_state, 'current_thread_id', 'None')}\n")
            f.write(f"Parent Message ID: {getattr(st.session_state, 'parent_message_id', 'None')}\n")
            f.write(f"Session Messages Count: {len(st.session_state.messages)}\n")
            f.write(f"Using Thread Context: {hasattr(st.session_state, 'current_thread_id') and st.session_state.current_thread_id is not None}\n")
            f.write(f"URL: {url}\n")
            f.write(f"\n=== PAYLOAD JSON ===\n")
            f.write(payload_json)
            f.write(f"\n\n=== SESSION MESSAGES SUMMARY ===\n")
            for i, msg in enumerate(st.session_state.messages):
                content_summary = 'No content'
                if msg.content:
                    content_item = msg.content[0].actual_instance
                    if hasattr(content_item, 'text'):
                        content_summary = content_item.text[:100]
                    elif hasattr(content_item, 'type'):
                        content_summary = f'type: {content_item.type}'
                f.write(f"Message {i}: {msg.role} - {content_summary}...\n")
            f.write(f"\n=== END LOG ===\n")
        print(f"Payload logged to: {log_filename}")
    except Exception as e:
        print(f"Failed to log payload: {e}")

    resp = requests.post(
        url=url,
        data=payload_json,
        headers={
            "Authorization": f'Bearer {PAT}',
            "Content-Type": "application/json",
        },
        stream=True,
        verify=False,
    )
    if resp.status_code < 400:
        return resp  # type: ignore
    else:
        raise Exception(f"Failed request with status {resp.status_code}: {resp.text}")


def stream_events(response: requests.Response):
    # Build tabbed UI for the assistant's response
    tabs = st.tabs(["Results", "SQL", "Data", "Citations"])  # Add Citations tab
    results_tab, sql_tab, data_tab, citations_tab = tabs

    # Containers for each tab
    with results_tab:
        # Create thinking expander at the top of results tab
        thinking_expander = st.expander("Thinking", expanded=False)
        thinking_placeholder = thinking_expander.empty()
        content = st.container()
        # Create copy button placeholder after content
        st.markdown("---")
        copy_button_col1, copy_button_col2 = st.columns([0.85, 0.15])
        with copy_button_col1:
            pass  # Empty space
        with copy_button_col2:
            copy_button_placeholder = st.empty()
    with sql_tab:
        sql_placeholder = st.empty()
    with data_tab:
        data_placeholder = st.empty()
    with citations_tab:
        citations_placeholder = st.container()

    # Content index to container section mapping (for streaming within Results tab)
    content_map = defaultdict(content.empty)
    # Content index to text buffer
    buffers = defaultdict(str)
    # Keep simple collectors for SQL, tables, and citations to render incrementally
    latest_sql: str | None = None
    last_executed_sql: str | None = None
    latest_table_df: pd.DataFrame | None = None
    # Citations state, collected per content index during stream
    citations_by_index: dict[int, list] = defaultdict(list)
    # Consolidated thinking buffer to accumulate all thinking across all steps for streaming
    consolidated_thinking: str = ""
    thinking_step_completed: bool = False  # Track if we've completed a thinking step
    # Track all text content for copy button
    all_streamed_text: list[dict] = []

    def _render_citations(current_by_index: dict[int, list]):
        try:
            citations_placeholder.empty()
            # Flatten all citations across sections (only final view needed)
            all_citations = []
            for cite_list in current_by_index.values():
                all_citations.extend(cite_list)
            
            # Deduplicate by doc_id + snippet
            seen_keys = set()
            unique_citations = []
            for c in all_citations:
                key = (c.get('link'), c.get('snippet'))
                if key not in seen_keys:
                    seen_keys.add(key)
                    unique_citations.append(c)
            
            if not unique_citations:
                citations_placeholder.info("No citations for this response")
                return
            with citations_placeholder:
                for idx, c in enumerate(unique_citations, 1):
                    title = c.get('title') or c.get('link') or 'Source'
                    link = c.get('link') or ''
                    snippet = c.get('snippet') or ''
                    
                    # Filter out image references like ![img-11.jpeg](img-11.jpeg)
                    import re
                    snippet = re.sub(r'!\[.*?\]\(.*?\)', '', snippet)
                    snippet = snippet.strip()
                    
                    if not snippet:
                        continue
                    
                    # Generate presigned URL if this is a cortex_search citation
                    display_link = link
                    if c.get('type') == 'cortex_search' and title:
                        try:
                            display_link = generate_presigned_url(title, session)
                        except Exception:
                            display_link = link  # Fallback to original link
                    
                    # Render citation with number
                    st.markdown(f"**{idx}.** [{title}]({display_link})")
                    st.markdown("")
                    
                    # Render snippet with markdown formatting
                    st.markdown(snippet)
                    st.markdown("---")
        except Exception:
            citations_placeholder.info("Failed to render citations")

    def _annotation_to_citation_dict(ann_inst) -> dict:
        try:
            # Cortex search cites: use doc_title for text and doc_id for link
            if isinstance(ann_inst, CortexSearchCitation):
                return {
                    'title': getattr(ann_inst, 'doc_title', None),
                    'link': getattr(ann_inst, 'doc_id', None),
                    'snippet': getattr(ann_inst, 'text', None),
                    'type': 'cortex_search',
                }
            # Web search cites: use URL for both link and title if no title available
            if isinstance(ann_inst, WebSearchCitation):
                url = getattr(ann_inst, 'source_url', None)
                return {
                    'title': url,
                    'link': url,
                    'snippet': getattr(ann_inst, 'text', None),
                    'type': 'web_search',
                }
        except Exception:
            pass
        return {}


    def _safe_execute_sql_to_df(sql: str) -> pd.DataFrame | None:
        try:
            # Only allow simple SELECT queries for safety
            if not isinstance(sql, str):
                return None
            sql_trim = sql.strip().strip(';')
            if not sql_trim:
                return None
            if not sql_trim.lower().startswith('select'):
                return None
            session = get_sf_connection()
            sdf = session.sql(sql_trim)
            # Apply a soft limit to protect UI if not already present
            # This uses Snowpark .limit which wraps the query
            sdf_limited = sdf.limit(1000)
            pdf = sdf_limited.to_pandas()
            try:
                session.close()
            except Exception:
                pass
            return pdf
        except Exception as _:
            return None

    spinner = st.spinner("Waiting for response...")
    spinner.__enter__()

    # Create response log file info
    import datetime
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    thread_info = f"thread_{st.session_state.current_thread_id}" if hasattr(st.session_state, 'current_thread_id') and st.session_state.current_thread_id else "no_thread"
    response_log_filename = f"response_log_{thread_info}_{timestamp}.txt"

    # Initialize response log
    response_events = []

    events = sseclient.SSEClient(response).events()

    for event in events:
        # Log raw event for comparison
        response_events.append(f"EVENT: {event.event}\nDATA: {event.data}\n{'='*50}\n")

        # Debug: Show all events we receive when we have a thread
        #if hasattr(st.session_state, 'current_thread_id'):
            #st.write(f"**Event Type:** {event.event}")
            #if event.event not in ['response.text.delta', 'response.thinking.delta']:  # Skip noisy events
                #st.write(f"**Event Data:** {event.data[:500]}...")

        # Debug: Show all events we receive
        #if hasattr(st.session_state, 'current_thread_id'):
            #st.write(f"**Debug Event:** {event.event} - Data: {event.data[:200]}...")

        match event.event:
            case "response.status":
                spinner.__exit__(None, None, None)
                data = StatusEventData.from_json(event.data)
                if data is None:
                    break
                spinner = st.spinner(data.message)
                spinner.__enter__()
            case "response.text.delta":
                data = TextDeltaEventData.from_json(event.data)
                if data is None:
                    break
                buffers[data.content_index] += data.text
                content_map[data.content_index].write(buffers[data.content_index])
                # Update copy button with accumulated text
                if data.content_index not in [item['index'] for item in all_streamed_text]:
                    all_streamed_text.append({'index': data.content_index, 'text': buffers[data.content_index]})
                else:
                    for item in all_streamed_text:
                        if item['index'] == data.content_index:
                            item['text'] = buffers[data.content_index]
                # Update copy button
                combined_text = "\\n\\n".join([item['text'] for item in all_streamed_text])
                if combined_text:
                    with copy_button_placeholder.container():
                        copy_button(combined_text, "streaming_response", "📋")
            case "response.text.annotation":
                # Collect citations arriving during stream (do not render incrementally)
                try:
                    ann_data = ResponseTextAnnotationEventData.from_json(event.data)
                    if ann_data and getattr(ann_data, 'annotation', None) is not None:
                        ann = ann_data.annotation.actual_instance
                        cdict = _annotation_to_citation_dict(ann)
                        if cdict:
                            citations_by_index[int(ann_data.content_index)].append(cdict)
                except Exception:
                    pass
            case "response.thinking.delta":
                # Accumulate thinking text and stream it to the thinking expander at top
                data = ThinkingDeltaEventData.from_json(event.data)
                if data is None:
                    break
                # If we completed a thinking step and new deltas arrive, add separator
                if thinking_step_completed and consolidated_thinking:
                    consolidated_thinking += "\n\n---\n\n"
                    thinking_step_completed = False
                # Add to consolidated thinking buffer
                consolidated_thinking += data.text
                # Stream to thinking placeholder at top of results
                thinking_placeholder.markdown(consolidated_thinking)
            case "response.thinking":
                # Mark end of current thinking step
                data = ThinkingEventData.from_json(event.data)
                if data is None:
                    break
                # Set flag so we know to add separator if more thinking arrives
                thinking_step_completed = True
            case "response.tool_use":
                # Tool use display commented out - not shown in UI
                data = ToolUseEventData.from_json(event.data)
                if data is None:
                    break
                # content_map[data.content_index].expander("Tool use").json(data)
                pass  # Process event but don't display
            case "response.tool_result":
                data = ToolResultEventData.from_json(event.data)
                if data is None:
                    break
                # Commented out tool_result display
                # Suppress full tool result JSON in Results tab (citations will appear only in Citations tab)

                # Try to extract SQL from tool results
                tool_type = (data.type or "").lower()
                try:
                    for item in data.content or []:
                        if not hasattr(item, 'actual_instance') or item.actual_instance is None:
                            continue
                        inst = item.actual_instance
                        if hasattr(inst, 'type') and inst.type == 'text' and hasattr(inst, 'text'):
                            # Heuristic: if the tool is text2sql or contains sql, treat as SQL
                            if 'sql' in tool_type or 'text2sql' in tool_type or 'query' in tool_type:
                                latest_sql = inst.text
                        elif hasattr(inst, 'type') and inst.type == 'json' and hasattr(inst, 'var_json'):
                            j = inst.var_json
                            # Common fields where SQL may be present
                            sql_fields = ['sql', 'query', 'queries']
                            for key in sql_fields:
                                if key in j:
                                    val = j[key]
                                    if isinstance(val, str):
                                        latest_sql = val
                                    elif isinstance(val, list):
                                        for v in val:
                                            if isinstance(v, str):
                                                latest_sql = v
                                    # Found at least one SQL field; no need to continue inner loop
                    # Render/update SQL tab with only the latest/final SQL
                    if latest_sql:
                        sql_placeholder.empty()
                        # sql_placeholder.markdown("Final SQL")
                        sql_placeholder.code(latest_sql, language='sql')
                except Exception as _:
                    # Best-effort extraction; ignore parsing errors
                    pass

                # Attempt to execute the most recent compiled SQL to populate Table tab
                try:
                    if latest_sql and latest_sql != last_executed_sql:
                        df_exec = _safe_execute_sql_to_df(latest_sql)
                        if df_exec is not None:
                            latest_table_df = df_exec
                            last_executed_sql = latest_sql
                            data_placeholder.empty()
                            if latest_table_df.empty:
                                data_placeholder.warning("Query returned 0 rows")
                            data_placeholder.dataframe(latest_table_df, use_container_width=True, height=400)
                except Exception:
                    pass

                # Collect citations from cortex_search tool_result JSON content
                try:
                    tool_type = (data.type or "").lower()
                    if 'cortex_search' in tool_type or 'search' in tool_type:
                        results_accum = []
                        for item in data.content or []:
                            if not hasattr(item, 'actual_instance') or item.actual_instance is None:
                                continue
                            inst = item.actual_instance
                            if hasattr(inst, 'type') and inst.type == 'json' and hasattr(inst, 'var_json'):
                                j = inst.var_json or {}
                                # Support either direct search_results or nested payload
                                sr = None
                                if isinstance(j, dict):
                                    if 'search_results' in j and isinstance(j['search_results'], list):
                                        sr = j['search_results']
                                if sr is None and isinstance(j, dict) and 'tool_result' in j:
                                    tr = j.get('tool_result') or {}
                                    if isinstance(tr, dict):
                                        cont = tr.get('content')
                                        if isinstance(cont, dict) and 'search_results' in cont:
                                            sr = cont['search_results']
                                if not sr:
                                    continue
                                for r in sr:
                                    if not isinstance(r, dict):
                                        continue
                                    title = r.get('doc_title')
                                    link = r.get('doc_id')
                                    snippet = r.get('text')
                                    conf = None
                                    cols = r.get('columns') or {}
                                    if isinstance(cols, dict):
                                        conf = cols.get('@CONFIDENCE_SCORE')
                                    results_accum.append({
                                        'title': title,
                                        'link': link,
                                        'snippet': snippet,
                                        'type': 'cortex_search',
                                        'confidence': conf,
                                    })
                        if results_accum:
                            citations_by_index[-1].extend(results_accum)
                except Exception:
                    pass
            case "response.chart":
                data = ChartEventData.from_json(event.data)
                if data is None:
                    break
                # Handle chart_spec being either a JSON string or a dict
                spec_raw = data.chart_spec
                try:
                    spec = json.loads(spec_raw) if isinstance(spec_raw, str) else spec_raw
                    # Normalize the spec for better rendering in Streamlit
                    spec = _prepare_vegalite_spec(spec) if isinstance(spec, dict) else spec
                    if isinstance(spec, dict):
                        content_map[data.content_index].vega_lite_chart(
                            spec,
                            use_container_width=True,
                        )
                    else:
                        # Fallback: show raw content if not a valid spec dict
                        content_map[data.content_index].warning("Received chart_spec in unexpected format; showing raw content.")
                        content_map[data.content_index].code(str(spec_raw))
                except Exception as e:
                    content_map[data.content_index].error(f"Failed to parse chart specification: {e}")
                    content_map[data.content_index].code(str(spec_raw))
            case "response.table":
                data = TableEventData.from_json(event.data)
                if data is None:
                    break
                rs = getattr(data, 'result_set', None)
                if rs is None or getattr(rs, 'data', None) is None:
                    break
                data_array = np.array(rs.data)
                rsmd = getattr(rs, 'result_set_meta_data', None)
                if rsmd is None or getattr(rsmd, 'row_type', None) is None:
                    break
                column_names = [col.name for col in rsmd.row_type]
                df = pd.DataFrame(data_array, columns=column_names)
                # Existing behavior in Results tab
                content_map[data.content_index].dataframe(df)
                # Also update Table tab with latest only
                latest_table_df = df
                data_placeholder.empty()
                if latest_table_df.empty:
                    data_placeholder.warning("Query returned 0 rows")
                data_placeholder.dataframe(latest_table_df)
            # Citations handling has been reverted per request; no special processing
            case "error":
                data = ErrorEventData.from_json(event.data)
                if data is None:
                    break
                st.error(f"Error: {data.message} (code: {data.code})")
                # Remove last user message, so we can retry from last successful response.
                st.session_state.messages.pop()
                return
            case "metadata":
                # Handle metadata events for thread message tracking
                try:
                    metadata = json.loads(event.data)
                    #st.write(f"**Found metadata event:** {metadata}")
                    # Track both user and assistant message IDs
                    if 'metadata' in metadata and 'message_id' in metadata['metadata']:
                        message_id = int(metadata['metadata'].get('message_id'))
                        role = metadata['metadata'].get('role')
                        
                        if role == 'user':
                            st.session_state.current_user_message_id = message_id
                            # Save user message to database with complete JSON
                            if hasattr(st.session_state, 'current_thread_data') and st.session_state.messages:
                                user_message = st.session_state.messages[-1]  # Latest user message
                                user_content = user_message.content[0].actual_instance.text if user_message.content else ''
                                # Save complete message JSON structure
                                user_message_json = user_message.to_json()
                                save_thread_info(
                                    st.session_state.current_thread_id,
                                    st.session_state.current_thread_data.get('thread_name', ''),
                                    message_id,
                                    message_content=user_content.replace("'", "''"),  # Escape quotes
                                    message_role='user',
                                    message_json=user_message_json
                                )
                        elif role == 'assistant':
                            st.session_state.current_assistant_message_id = message_id
                            # The assistant's message_id becomes the parent_message_id for the next user message
                            st.session_state.parent_message_id = message_id
                            
                        # Store all message IDs for tracking
                        if not hasattr(st.session_state, 'message_ids_history'):
                            st.session_state.message_ids_history = []
                        st.session_state.message_ids_history.append({
                            'role': role,
                            'message_id': message_id
                        })
                except Exception as e:
                    st.write(f"**Metadata parsing error:** {e}")
            case "response":
                data = Message.from_json(event.data)
                if data is None:
                    break

                # Create clean message for display (without thinking content)
                clean_content = []
                for content_item in data.content:
                    inst = getattr(content_item, 'actual_instance', None)
                    if not inst:
                        continue
                    content_type = getattr(inst, 'type', None)
                    if content_type and content_type != 'thinking':  # Exclude thinking from display
                        clean_content.append(content_item)

                clean_display_message = Message(
                    role=data.role,
                    content=clean_content
                )

                # Store clean message for display (no thinking)
                st.session_state.messages.append(clean_display_message)

                # Save assistant message to database if we have thread context
                if (hasattr(st.session_state, 'current_thread_data') and
                    hasattr(st.session_state, 'current_assistant_message_id') and
                    st.session_state.current_assistant_message_id):

                    # Create clean message WITHOUT thinking content for storage
                    clean_content = []
                    assistant_content = ''

                    for content_item in data.content:
                        inst = getattr(content_item, 'actual_instance', None)
                        if not inst:
                            continue
                        # Skip thinking content - only store final response elements
                        content_type = getattr(inst, 'type', None)
                        if content_type and content_type != 'thinking':  # Exclude thinking data
                            clean_content.append(content_item)

                            # Extract text for summary
                            if hasattr(inst, 'text'):
                                assistant_content += inst.text

                    # Create clean message object with only final response elements (no thinking)
                    clean_message = Message(
                        role=data.role,
                        content=clean_content
                    )

                    # Save clean message JSON (without thinking) and complete response
                    clean_message_json = clean_message.to_json()
                    response_json = event.data  # Complete raw response as received

                    save_thread_info(
                        st.session_state.current_thread_id,
                        st.session_state.current_thread_data.get('thread_name', ''),
                        st.session_state.current_assistant_message_id,
                        message_content=assistant_content.replace("'", "''"),  # Escape quotes
                        message_role='assistant',
                        message_json=clean_message_json,  # Clean message without thinking
                        response_json=response_json
                    )

                # Check if this response contains message_id
                try:
                    response_data = json.loads(event.data)
                    #st.write(f"**Response event data:** {response_data}")
                except:
                    pass

                # Finalize tabs based on final outcome
                try:
                    # Ensure SQL tab shows only the final SQL
                    if latest_sql:
                        sql_placeholder.empty()
                        sql_placeholder.markdown("Final SQL")
                        sql_placeholder.code(latest_sql, language='sql')
                    else:
                        sql_placeholder.info("No SQL to display for this response")

                    # Prefer executing final SQL if available to populate Data tab
                    if latest_sql and (last_executed_sql != latest_sql or latest_table_df is None):
                        df_exec = _safe_execute_sql_to_df(latest_sql)
                        if df_exec is not None:
                            latest_table_df = df_exec
                            last_executed_sql = latest_sql

                    # If still no table from execution, try to build from final message content (table type)
                    if latest_table_df is None and hasattr(data, 'content'):
                        for content_item in data.content:
                            inst = getattr(content_item, 'actual_instance', None)
                            if not inst:
                                continue
                            ctype = getattr(inst, 'type', None)
                            if ctype == 'table':
                                table_obj = getattr(inst, 'table', None)
                                if table_obj and getattr(table_obj, 'result_set', None) is not None and getattr(table_obj.result_set, 'data', None) is not None:
                                    data_array = np.array(table_obj.result_set.data)
                                    rsmd = getattr(table_obj.result_set, 'result_set_meta_data', None)
                                    if rsmd and getattr(rsmd, 'row_type', None) is not None:
                                        column_names = [col.name for col in rsmd.row_type]
                                        latest_table_df = pd.DataFrame(data_array, columns=column_names)
                                        break

                    # Render Table tab even if empty (show 0-rows warning)
                    if latest_table_df is not None:
                        data_placeholder.empty()
                        if latest_table_df.empty:
                            data_placeholder.warning("Query returned 0 rows")
                        data_placeholder.dataframe(latest_table_df)
                    else:
                        # Leave placeholder with a minimal message to indicate finalization occurred
                        data_placeholder.info("No table to display for this response")

                    # Build citations from final message content (ensures late annotations are included)
                    built_citations = defaultdict(list)
                    try:
                        # Start from any citations collected during stream
                        for k, v in citations_by_index.items():
                            built_citations[k].extend(v)

                        # Also parse annotations from the final message content
                        for idx, content_item in enumerate(getattr(data, 'content', []) or []):
                            inst = getattr(content_item, 'actual_instance', None)
                            if not inst or getattr(inst, 'type', None) != 'text':
                                continue
                            anns = getattr(inst, 'annotations', None) or []
                            for ann in anns:
                                ann_inst = getattr(ann, 'actual_instance', None)
                                cdict = _annotation_to_citation_dict(ann_inst)
                                if cdict:
                                    built_citations[int(idx)].append(cdict)

                        # Preserve original order from JSON response (no deduplication)
                        _render_citations(built_citations)
                    except Exception:
                        pass

                    # Persist per-assistant view info so tabs reappear on rerun
                    try:
                        # Ensure persistence structures
                        if not hasattr(st.session_state, 'assistant_views'):
                            st.session_state.assistant_views = {}
                        if not hasattr(st.session_state, 'assistant_views_by_index'):
                            st.session_state.assistant_views_by_index = []

                        # Build payload once
                        table_payload = None
                        if latest_table_df is not None:
                            try:
                                table_payload = {
                                    'columns': list(latest_table_df.columns),
                                    'data': latest_table_df.values.tolist(),
                                }
                            except Exception:
                                table_payload = None
                        # Persist citations with view for later re-render
                        citations_payload = None
                        try:
                            # compact into serializable structure
                            citations_payload = {str(k): v for k, v in built_citations.items()}
                        except Exception:
                            citations_payload = None

                        view_payload = {
                            'sql': latest_sql,
                            'table': table_payload,
                            'citations': citations_payload,
                            'thinking': consolidated_thinking,  # Persist thinking
                        }

                        # Debug: Log what we're persisting
                        print(f"DEBUG: Persisting thinking length: {len(consolidated_thinking) if consolidated_thinking else 0}")

                        # Persist by message_id if available
                        msg_id = getattr(st.session_state, 'current_assistant_message_id', None)
                        if msg_id:
                            st.session_state.assistant_views[int(msg_id)] = view_payload

                        # Always append by index as a fallback (order of assistant messages)
                        st.session_state.assistant_views_by_index.append(view_payload)
                    except Exception:
                        # Non-fatal persistence error
                        pass
                except Exception:
                    # Non-fatal finalize step
                    pass
            case _:
                # Catch any other events we might not be handling
                if hasattr(st.session_state, 'current_thread_id'):
                    a=1 #dummy statement to avoid warning
                    #st.write(f" ")
                    #st.write(f"**Unhandled event:** {event.event}")
    spinner.__exit__(None, None, None)

    # Write raw response log
    try:
        with open(response_log_filename, 'w', encoding='utf-8') as f:
            f.write(f"=== RAW RESPONSE LOG ===\n")
            f.write(f"Timestamp: {datetime.datetime.now()}\n")
            f.write(f"Thread ID: {getattr(st.session_state, 'current_thread_id', 'None')}\n")
            f.write(f"Total Events: {len(response_events)}\n")
            f.write(f"\n=== RAW EVENT STREAM ===\n")
            for event_log in response_events:
                f.write(event_log)
            f.write(f"\n=== END RESPONSE LOG ===\n")
        print(f"Response logged to: {response_log_filename}")
    except Exception as e:
        print(f"Failed to log response: {e}")


def process_new_message(prompt: str) -> None:
    message = Message(
        role="user",
        content=[MessageContentItem(TextContentItem(type="text", text=prompt))],
    )
    render_message(message)
    st.session_state.messages.append(message)

    with st.chat_message("assistant"):
        with st.spinner("Sending request..."):
            response = agent_run()
        st.markdown(
            f"```request_id: {response.headers.get('X-Snowflake-Request-Id')}```"
        )
        stream_events(response)


def render_message(msg: Message, assistant_index: int | None = None):
    def _get_assistant_message_id_at(index: int | None) -> int | None:
        if index is None:
            return None
        try:
            ids = [item.get('message_id') for item in st.session_state.get('message_ids_history', []) if item.get('role') == 'assistant']
            if index < len(ids):
                return int(ids[index])
        except Exception:
            pass
        return None

    with st.chat_message(msg.role):
        # For assistant messages, render persistent tabs: Results | SQL | Data | Citations
        if msg.role == 'assistant':
            tabs = st.tabs(["Results", "SQL", "Data", "Citations"])
            results_tab, sql_tab, data_tab, citations_tab = tabs

            # Lookup persisted view data (prefer message_id, fallback to index)
            view_sql = None
            view_table = None
            view_thinking = None
            try:
                msg_id = _get_assistant_message_id_at(assistant_index)
                if msg_id and hasattr(st.session_state, 'assistant_views'):
                    view = st.session_state.assistant_views.get(int(msg_id))
                    if isinstance(view, dict):
                        view_sql = view.get('sql')
                        view_thinking = view.get('thinking')
                        vt = view.get('table')
                        if isinstance(vt, dict) and 'columns' in vt and 'data' in vt:
                            try:
                                view_table = pd.DataFrame(vt['data'], columns=vt['columns'])
                            except Exception:
                                view_table = None
                # Fallback by index if still empty
                if (view_sql is None and view_table is None and view_thinking is None) and assistant_index is not None:
                    views_list = st.session_state.get('assistant_views_by_index', None)
                    if isinstance(views_list, list) and assistant_index < len(views_list):
                        v = views_list[assistant_index]
                        if isinstance(v, dict):
                            view_sql = v.get('sql')
                            view_thinking = v.get('thinking')
                            vt2 = v.get('table')
                            if isinstance(vt2, dict) and 'columns' in vt2 and 'data' in vt2:
                                try:
                                    view_table = pd.DataFrame(vt2['data'], columns=vt2['columns'])
                                except Exception:
                                    view_table = None
            except Exception:
                pass

            # Results tab: render original content items
            with results_tab:
                # Collect all text content first for copy button
                all_text_content = []
                for content_item in msg.content:
                    inst = getattr(content_item, 'actual_instance', None)
                    if inst and getattr(inst, 'type', None) == 'text' and hasattr(inst, 'text'):
                        all_text_content.append(inst.text)
                
                # Display thinking
                if view_thinking:
                    print(f"DEBUG: Rendering thinking for assistant_index {assistant_index}, length: {len(view_thinking)}")
                    with st.expander("Thinking", expanded=False):
                        st.markdown(view_thinking)
                else:
                    print(f"DEBUG: No thinking to render for assistant_index {assistant_index}")
                
                for content_item in msg.content:
                    inst = getattr(content_item, 'actual_instance', None)
                    if not inst:
                        continue
                    ctype = getattr(inst, 'type', None)
                    
                    # Filter out tool_use and tool_result - never display them
                    if ctype in ('tool_use', 'tool_result'):
                        continue
                    
                    if ctype == "text":
                        if hasattr(inst, 'text'):
                            st.markdown(inst.text)
                    elif ctype == "chart":
                        # Handle chart_spec being either a JSON string or a dict
                        spec_raw = getattr(getattr(inst, 'chart', None), 'chart_spec', None)
                        try:
                            spec = json.loads(spec_raw) if isinstance(spec_raw, str) else spec_raw
                            # Normalize the spec for better rendering in Streamlit
                            spec = _prepare_vegalite_spec(spec) if isinstance(spec, dict) else spec
                            if isinstance(spec, dict):
                                st.vega_lite_chart(spec, use_container_width=True)
                            else:
                                st.warning("Received chart_spec in unexpected format; showing raw content.")
                                st.code(str(spec_raw))
                        except Exception as e:
                            st.error(f"Failed to parse chart specification: {e}")
                            st.code(str(spec_raw))
                    elif ctype == "table":
                        table_obj = getattr(inst, 'table', None)
                        if table_obj and getattr(table_obj, 'result_set', None) is not None and getattr(table_obj.result_set, 'data', None) is not None:
                            data_array = np.array(table_obj.result_set.data)
                            rsmd = getattr(table_obj.result_set, 'result_set_meta_data', None)
                            if rsmd and getattr(rsmd, 'row_type', None) is not None:
                                column_names = [col.name for col in rsmd.row_type]
                                st.dataframe(pd.DataFrame(data_array, columns=column_names))
                    else:
                        with st.expander(str(ctype)):
                            try:
                                st.json(inst.to_json() if hasattr(inst, 'to_json') else str(inst))
                            except Exception:
                                st.write(str(inst))
                
                # Add copy button after all content
                if all_text_content:
                    st.markdown("---")  # Divider before copy button
                    copy_col1, copy_col2 = st.columns([0.85, 0.15])
                    with copy_col1:
                        pass  # Empty space
                    with copy_col2:
                        combined_text = "\\n\\n".join(all_text_content)
                        copy_button(combined_text, f"assistant_{assistant_index}_{id(msg)}", "📋")

            # SQL tab
            with sql_tab:
                if view_sql:
                    st.markdown("Final SQL")
                    st.code(view_sql, language='sql')
                else:
                    st.info("No SQL to display for this response")

            # Data tab (prefer persisted table; else attempt to derive from content)
            with data_tab:
                shown = False
                if view_table is not None:
                    st.dataframe(view_table)
                    shown = True
                else:
                    # Fallback: try to reconstruct from a 'table' content item
                    try:
                        for content_item in msg.content:
                            inst = getattr(content_item, 'actual_instance', None)
                            if not inst:
                                continue
                            ctype = getattr(inst, 'type', None)
                            if ctype == 'table':
                                table_obj = getattr(inst, 'table', None)
                                if table_obj and getattr(table_obj, 'result_set', None) is not None and getattr(table_obj.result_set, 'data', None) is not None:
                                    data_array = np.array(table_obj.result_set.data)
                                    rsmd = getattr(table_obj.result_set, 'result_set_meta_data', None)
                                    if rsmd and getattr(rsmd, 'row_type', None) is not None:
                                        column_names = [col.name for col in rsmd.row_type]
                                        df = pd.DataFrame(data_array, columns=column_names)
                                        st.dataframe(df)
                                        shown = True
                                        break
                    except Exception:
                        pass
                if not shown:
                    st.info("No table to display for this response")
            
            # Citations tab
            with citations_tab:
                # Prefer persisted citations; else derive from message content
                try:
                    view = None
                    msg_id = _get_assistant_message_id_at(assistant_index)
                    if msg_id and hasattr(st.session_state, 'assistant_views'):
                        view = st.session_state.assistant_views.get(int(msg_id))
                    if view is None and assistant_index is not None:
                        views_list = st.session_state.get('assistant_views_by_index', None)
                        if isinstance(views_list, list) and assistant_index < len(views_list):
                            view = views_list[assistant_index]

                    citations_payload = None
                    if isinstance(view, dict):
                        citations_payload = view.get('citations')

                    def _render_cites(cites_by_idx: dict[int, list]):
                        # Flatten citations across sections for final-only view
                        all_cites = []
                        for cite_list in cites_by_idx.values():
                            all_cites.extend(cite_list)
                        
                        # Deduplicate by doc_id + snippet
                        seen_keys = set()
                        unique_cites = []
                        for c in all_cites:
                            key = (c.get('link'), c.get('snippet'))
                            if key not in seen_keys:
                                seen_keys.add(key)
                                unique_cites.append(c)
                        
                        if not unique_cites:
                            st.info("No citations for this response")
                            return
                        for idx, c in enumerate(unique_cites, 1):
                            title = c.get('title') or c.get('link') or 'Source'
                            link = c.get('link') or ''
                            snippet = c.get('snippet') or ''
                            
                            # Filter out image references like ![img-11.jpeg](img-11.jpeg)
                            import re
                            snippet = re.sub(r'!\[.*?\]\(.*?\)', '', snippet)
                            snippet = snippet.strip()
                            
                            if not snippet:
                                continue
                            
                            # Generate presigned URL if this is a cortex_search citation
                            display_link = link
                            if c.get('type') == 'cortex_search' and title:
                                try:
                                    display_link = generate_presigned_url(title, session)
                                except Exception:
                                    display_link = link  # Fallback to original link
                            
                            # Render citation with number
                            st.markdown(f"**{idx}.** [{title}]({display_link})")
                            st.markdown("")
                            
                            # Render snippet with markdown formatting
                            st.markdown(snippet)
                            st.markdown("---")

                    # If we have persisted structure
                    if isinstance(citations_payload, dict):
                        try:
                            cites_by_idx = {int(k): v for k, v in citations_payload.items()}
                        except Exception:
                            cites_by_idx = {}
                        _render_cites(cites_by_idx)
                    else:
                        # Derive from message content
                        cites_by_idx = defaultdict(list)
                        for idx, content_item in enumerate(getattr(msg, 'content', []) or []):
                            inst = getattr(content_item, 'actual_instance', None)
                            if not inst or getattr(inst, 'type', None) != 'text':
                                continue
                            anns = getattr(inst, 'annotations', None) or []
                            for ann in anns:
                                ann_inst = getattr(ann, 'actual_instance', None)
                                if isinstance(ann_inst, CortexSearchCitation):
                                    cites_by_idx[int(idx)].append({
                                        'title': getattr(ann_inst, 'doc_title', None),
                                        'link': getattr(ann_inst, 'doc_id', None),
                                        'snippet': getattr(ann_inst, 'text', None),
                                        'type': 'cortex_search'
                                    })
                                elif isinstance(ann_inst, WebSearchCitation):
                                    url = getattr(ann_inst, 'source_url', None)
                                    cites_by_idx[int(idx)].append({
                                        'title': url,
                                        'link': url,
                                        'snippet': getattr(ann_inst, 'text', None),
                                        'type': 'web_search'
                                    })
                        _render_cites(cites_by_idx)
                except Exception:
                    st.info("No citations for this response")
        else:
            # Non-assistant messages (user) - render text on left, copy button on top right
            user_text = ""
            for content_item in msg.content:
                inst = getattr(content_item, 'actual_instance', None)
                if not inst:
                    continue
                ctype = getattr(inst, 'type', None)
                if ctype == "text":
                    if hasattr(inst, 'text'):
                        user_text = inst.text
                        # Render copy button at top right with text on left
                        col1, col2 = st.columns([0.92, 0.08])
                        with col1:
                            st.markdown(inst.text)
                        with col2:
                            copy_button(user_text, f"user_{id(msg)}", "📋")
                        break
            
            # Render other content types
            for content_item in msg.content:
                inst = getattr(content_item, 'actual_instance', None)
                if not inst:
                    continue
                ctype = getattr(inst, 'type', None)
                if ctype == "text":
                    continue  # Already rendered above
                elif ctype == "chart":
                    spec_raw = getattr(getattr(inst, 'chart', None), 'chart_spec', None)
                    try:
                        spec = json.loads(spec_raw) if isinstance(spec_raw, str) else spec_raw
                        spec = _prepare_vegalite_spec(spec) if isinstance(spec, dict) else spec
                        if isinstance(spec, dict):
                            st.vega_lite_chart(spec, use_container_width=True)
                        else:
                            st.warning("Received chart_spec in unexpected format; showing raw content.")
                            st.code(str(spec_raw))
                    except Exception as e:
                        st.error(f"Failed to parse chart specification: {e}")
                        st.code(str(spec_raw))
                elif ctype == "table":
                    table_obj = getattr(inst, 'table', None)
                    if table_obj and getattr(table_obj, 'result_set', None) is not None and getattr(table_obj.result_set, 'data', None) is not None:
                        data_array = np.array(table_obj.result_set.data)
                        rsmd = getattr(table_obj.result_set, 'result_set_meta_data', None)
                        if rsmd and getattr(rsmd, 'row_type', None) is not None:
                            column_names = [col.name for col in rsmd.row_type]
                            st.dataframe(pd.DataFrame(data_array, columns=column_names))
                else:
                    with st.expander(str(ctype)):
                        try:
                            st.json(inst.to_json() if hasattr(inst, 'to_json') else str(inst))
                        except Exception:
                            st.write(str(inst))


st.title("Cortex Agents", anchor=False)

with st.sidebar:
    # Thread name input
    thread_name_input = st.text_input("Thread Name (optional)", placeholder="Enter custom thread name")
    
    # Start New Thread button with functionality
    if st.button("Start New Thread"):
        custom_name = thread_name_input.strip() if thread_name_input.strip() else None
        thread_data = clear_chat_session(custom_name)
        if thread_data:
            st.success(f"New thread created!")
            st.rerun()
    
    st.divider()
    
    # Retrieve Conversation section
    st.subheader("Retrieve Conversation")
    
    # Method 1: Direct thread ID input
    with st.expander("Load by Thread ID"):
        input_thread_id = st.number_input("Thread ID", min_value=1, step=1, format="%d")
        if st.button("Load Conversation"):
            if input_thread_id:
                if load_conversation_context(input_thread_id):
                    st.success(f"Loaded thread {input_thread_id}")
                    st.rerun()
                else:
                    st.error("Thread not found or failed to load")
    
    # Method 2: Select from recent threads
    with st.expander("Recent Threads"):
        recent_threads = get_user_threads()
        if recent_threads:
            for thread in recent_threads[:5]:  # Show last 5 threads
                thread_label = f"{thread['thread_name']} (ID: {thread['thread_id']}) - {thread['last_updated']}"
                if st.button(thread_label, key=f"load_{thread['thread_id']}"):
                    if load_conversation_context(thread['thread_id']):
                        st.success(f"Loaded: {thread['thread_name']}")
                        st.rerun()
        else:
            st.write("No recent threads found")
    
    st.divider()
    
    # Show current thread metadata if exists
    if hasattr(st.session_state, 'current_thread_data'):
        st.write(f"**Thread Data:** {st.session_state.current_thread_data}")
    
    # Session Data expandable panel at bottom
    with st.expander("Session Data"):
        if st.session_state:
            for key, value in st.session_state.items():
                st.write(f"**{key}**: {value}")
        else:
            st.write("No session data")

if "messages" not in st.session_state:
    st.session_state.messages = []

assistant_counter = 0
for message in st.session_state.messages:
    idx = assistant_counter if getattr(message, 'role', None) == 'assistant' else None
    render_message(message, assistant_index=idx)
    if getattr(message, 'role', None) == 'assistant':
        assistant_counter += 1

if user_input := st.chat_input("What is your question?"):
    process_new_message(prompt=user_input)