% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_triangle_mesh_aabb
% MEX interface test for quadriga_lib.triangle_mesh_aabb.

mesh = [  -1     1     1   ,    1    -1     1   ,    1     1     1;   %  1 Top NorthEast
           1    -1     1   ,   -1    -1    -1   ,    1    -1    -1;   %  2 South Lower
          -1    -1     1   ,   -1     1    -1   ,   -1    -1    -1;   %  3 West Lower
           1     1    -1   ,   -1    -1    -1   ,   -1     1    -1;   %  4 Bottom NorthWest
           1     1     1   ,    1    -1    -1   ,    1     1    -1;   %  5 East Lower
          -1     1     1   ,    1     1    -1   ,   -1     1    -1;   %  6 North Lower
          -1     1     1   ,   -1    -1     1   ,    1    -1     1;   %  7 Top SouthWest
           1    -1     1   ,   -1    -1     1   ,   -1    -1    -1;   %  8 South Upper
          -1    -1     1   ,   -1     1     1   ,   -1     1    -1;   %  9 West Upper
           1     1    -1   ,    1    -1    -1   ,   -1    -1    -1;   % 10 Bottom SouthEast
           1     1     1   ,    1    -1     1   ,    1    -1    -1;   % 11 East Upper
          -1     1     1   ,    1     1     1   ,    1     1    -1 ]; % 12 North Upper

mesh_sub = quadriga_lib.subdivide_triangles(mesh, 3);

% No output
quadriga_lib.triangle_mesh_aabb( mesh_sub );

% Whole mesh, no sub-mesh index
aabb = quadriga_lib.triangle_mesh_aabb( mesh_sub );
assertElementsAlmostEqual( aabb, [-1 1 -1 1 -1 1], 'absolute', 1e-14 );

% Segmented mesh: one AABB per sub-mesh
[mesh_seg, sub_mesh_ind] = quadriga_lib.triangle_mesh_segmentation(mesh_sub, 64);
assertTrue( numel(sub_mesh_ind) > 1 );

aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind );
assertTrue( size(aabb,1) == numel(sub_mesh_ind) );

assertElementsAlmostEqual( max(abs(aabb)), [1 1 1 1 1 1], 'absolute', 1e-14 );

aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind, 8 );
assertTrue( size(aabb,1) == 8 );

assertElementsAlmostEqual( max(abs(aabb)), [1 1 1 1 1 1], 'absolute', 1e-14 );
assertElementsAlmostEqual( min(abs(aabb)), [0 0 0 0 0 0], 'absolute', 1e-14 );

try % 2 outputs
    [~,~] = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % 0 inputs
    aabb = quadriga_lib.triangle_mesh_aabb(  );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % 4 inputs
    aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind, 1, 1 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % Wrong mesh
    aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg(:,1:8)  );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''mesh'' must have at least 9 columns containing x,y,z coordinates of 3 vertices.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % Wrong sub mesh index
    aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind + uint32([1;0;0]));
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''sub_mesh_ind'' must start at the first mesh face.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % Wrong sub mesh index
    aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind + uint32([0;0;1000]));
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Entries of ''sub_mesh_ind'' cannot point beyond the last mesh face.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % Wrong sub mesh index
    aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind + uint32([0;1000;0]));
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Entries of ''sub_mesh_ind'' must be strictly increasing.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % Wrong vec size
    aabb = quadriga_lib.triangle_mesh_aabb( mesh_seg, sub_mesh_ind, 0 );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''vec_size'' cannot be 0.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

end
