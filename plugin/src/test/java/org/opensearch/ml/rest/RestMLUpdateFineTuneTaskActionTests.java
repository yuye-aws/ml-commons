/*
 * Copyright OpenSearch Contributors
 * SPDX-License-Identifier: Apache-2.0
 */

package org.opensearch.ml.rest;

import static org.mockito.ArgumentMatchers.any;
import static org.mockito.ArgumentMatchers.eq;
import static org.mockito.Mockito.doAnswer;
import static org.mockito.Mockito.spy;
import static org.mockito.Mockito.times;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

import java.util.HashMap;
import java.util.List;
import java.util.Map;

import org.junit.Before;
import org.junit.Rule;
import org.junit.rules.ExpectedException;
import org.mockito.ArgumentCaptor;
import org.mockito.Mock;
import org.mockito.MockitoAnnotations;
import org.opensearch.OpenSearchParseException;
import org.opensearch.common.settings.Settings;
import org.opensearch.common.xcontent.XContentType;
import org.opensearch.core.common.Strings;
import org.opensearch.core.common.bytes.BytesArray;
import org.opensearch.core.xcontent.NamedXContentRegistry;
import org.opensearch.ml.common.settings.MLFeatureEnabledSetting;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateAction;
import org.opensearch.ml.common.transport.finetune.MLFineTuneTaskUpdateRequest;
import org.opensearch.rest.RestChannel;
import org.opensearch.rest.RestHandler;
import org.opensearch.rest.RestRequest;
import org.opensearch.test.OpenSearchTestCase;
import org.opensearch.test.rest.FakeRestRequest;
import org.opensearch.threadpool.TestThreadPool;
import org.opensearch.threadpool.ThreadPool;
import org.opensearch.transport.client.node.NodeClient;

public class RestMLUpdateFineTuneTaskActionTests extends OpenSearchTestCase {
    @Rule
    public ExpectedException exceptionRule = ExpectedException.none();

    private RestMLUpdateFineTuneTaskAction restMLUpdateFineTuneTaskAction;
    private NodeClient client;
    private ThreadPool threadPool;

    @Mock
    private MLFeatureEnabledSetting mlFeatureEnabledSetting;

    @Mock
    RestChannel channel;

    @Before
    public void setup() {
        MockitoAnnotations.openMocks(this);
        when(mlFeatureEnabledSetting.isMultiTenancyEnabled()).thenReturn(false);
        threadPool = new TestThreadPool(this.getClass().getSimpleName() + "ThreadPool");
        client = spy(new NodeClient(Settings.EMPTY, threadPool));
        restMLUpdateFineTuneTaskAction = new RestMLUpdateFineTuneTaskAction(mlFeatureEnabledSetting);
    }

    @Override
    public void tearDown() throws Exception {
        super.tearDown();
        threadPool.shutdown();
        client.close();
    }

    public void testConstructor() {
        RestMLUpdateFineTuneTaskAction action = new RestMLUpdateFineTuneTaskAction(mlFeatureEnabledSetting);
        assertNotNull(action);
    }

    public void testGetName() {
        String actionName = restMLUpdateFineTuneTaskAction.getName();
        assertFalse(Strings.isNullOrEmpty(actionName));
        assertEquals("ml_update_fine_tune_task_action", actionName);
    }

    public void testRoutes() {
        List<RestHandler.Route> routes = restMLUpdateFineTuneTaskAction.routes();
        assertNotNull(routes);
        assertFalse(routes.isEmpty());
        RestHandler.Route route = routes.get(0);
        assertEquals(RestRequest.Method.POST, route.getMethod());
        assertEquals("/_plugins/_ml/fine_tune/tasks/{task_id}", route.getPath());
    }

    public void testUpdateFineTuneTaskRequest() throws Exception {
        doAnswer(invocation -> {
            invocation.getArgument(2);
            return null;
        }).when(client).execute(eq(MLFineTuneTaskUpdateAction.INSTANCE), any(), any());

        RestRequest request = getRestRequest();
        restMLUpdateFineTuneTaskAction.handleRequest(request, channel, client);
        ArgumentCaptor<MLFineTuneTaskUpdateRequest> argumentCaptor = ArgumentCaptor.forClass(MLFineTuneTaskUpdateRequest.class);
        verify(client, times(1)).execute(eq(MLFineTuneTaskUpdateAction.INSTANCE), argumentCaptor.capture(), any());
        MLFineTuneTaskUpdateRequest updateRequest = argumentCaptor.getValue();
        assertEquals("test_task_id", updateRequest.getTaskId());
    }

    public void testUpdateFineTuneTaskRequestWithEmptyContent() throws Exception {
        exceptionRule.expect(OpenSearchParseException.class);
        exceptionRule.expectMessage("Failed to update fine tune task: Request body is empty");
        RestRequest request = getRestRequestWithEmptyContent();
        restMLUpdateFineTuneTaskAction.handleRequest(request, channel, client);
    }

    public void testUpdateFineTuneTaskRequestWithNullId() throws Exception {
        exceptionRule.expect(OpenSearchParseException.class);
        exceptionRule.expectMessage("Failed to update fine tune task: id parameter is required");
        RestRequest request = getRestRequestWithNullId();
        restMLUpdateFineTuneTaskAction.handleRequest(request, channel, client);
    }

    private RestRequest getRestRequest() {
        RestRequest.Method method = RestRequest.Method.POST;
        String requestContent = "{\"state\":\"COMPLETED\"}";
        Map<String, String> params = new HashMap<>();
        params.put("task_id", "test_task_id");
        return new FakeRestRequest.Builder(NamedXContentRegistry.EMPTY)
            .withMethod(method)
            .withParams(params)
            .withContent(new BytesArray(requestContent), XContentType.JSON)
            .build();
    }

    private RestRequest getRestRequestWithEmptyContent() {
        RestRequest.Method method = RestRequest.Method.POST;
        Map<String, String> params = new HashMap<>();
        params.put("task_id", "test_task_id");
        return new FakeRestRequest.Builder(NamedXContentRegistry.EMPTY)
            .withMethod(method)
            .withParams(params)
            .withContent(new BytesArray(""), XContentType.JSON)
            .build();
    }

    private RestRequest getRestRequestWithNullId() {
        RestRequest.Method method = RestRequest.Method.POST;
        String requestContent = "{\"state\":\"COMPLETED\"}";
        Map<String, String> params = new HashMap<>();
        return new FakeRestRequest.Builder(NamedXContentRegistry.EMPTY)
            .withMethod(method)
            .withParams(params)
            .withContent(new BytesArray(requestContent), XContentType.JSON)
            .build();
    }
}
