% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_qdant_write
% MEX interface test for quadriga_lib.qdant_write.
% Physics validation lives in the Catch2 suite (test_qdant_write.cpp).

%% Single arrayant: write and read back
if exist( 'testm.qdant','file' )
    delete('testm.qdant');
end

azimuth_grid    = [-1.5,0,1.5,2] * pi/2;
elevation_grid  = [-0.9,0,0.9] * pi/2;
e_theta_re      = reshape(1:12,3,[])/2;
e_theta_im      = -reshape(1:12,3,[])*0.002;
e_phi_re        = -reshape(1:12,3,[]);
e_phi_im        = -reshape(1:12,3,[])*0.001;
element_pos     = [1;2;4];
port_weights_re     = 1;
port_weights_im     = 0.1;
center_freq     = 2e9;
name            = 'name';

id_file = quadriga_lib.qdant_write( 'testm.qdant', mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
    azimuth_grid, elevation_grid, element_pos, port_weights_re, port_weights_im, center_freq, name ) );

assert( id_file == 1 );

[antI, layout] = quadriga_lib.qdant_read('testm.qdant');
e_theta_reI = real(antI.e_theta); e_theta_imI = imag(antI.e_theta); e_phi_reI = real(antI.e_phi); e_phi_imI = imag(antI.e_phi);
azimuth_gridI = antI.azimuth_grid; elevation_gridI = antI.elevation_grid; element_posI = antI.element_pos;
port_weights_reI = real(antI.port_weights); port_weights_imI = imag(antI.port_weights); center_frequencyI = antI.center_freq; nameI = antI.name;

assertElementsAlmostEqual( azimuth_grid, azimuth_gridI, 'absolute', 1e-6 );
assertElementsAlmostEqual( elevation_grid, elevation_gridI, 'absolute', 1e-6 );
assertElementsAlmostEqual( e_theta_reI, e_theta_re, 'absolute', 1e-4 );
assertElementsAlmostEqual( e_theta_imI, e_theta_im, 'absolute', 1e-4 );
assertElementsAlmostEqual( e_phi_reI, e_phi_re, 'absolute', 1e-4 );
assertElementsAlmostEqual( e_phi_imI, e_phi_im, 'absolute', 1e-4 );
assertElementsAlmostEqual( element_posI, element_pos, 'absolute', 1e-4 );
assertElementsAlmostEqual( port_weights_reI, port_weights_re, 'absolute', 1e-4 );
assertElementsAlmostEqual( port_weights_imI, port_weights_im, 'absolute', 1e-4 );
assertElementsAlmostEqual( center_frequencyI, center_freq, 'absolute', 1e-4 );
assertTrue( strcmp(nameI,name) );
assertEqual( layout, uint32(1) );

delete('testm.qdant');

%% Append to an existing file; ids and layout

f = fopen( 'testm.qdant','w' );
fprintf(f,'%s\n','<qdant><arrayant>');
fprintf(f,'%s\n','<name>bla</name>');
fprintf(f,'%s\n','<ElevationGrid>-90 -45 0 45 90</ElevationGrid>');
fprintf(f,'%s\n','<AzimuthGrid>-180 0 90</AzimuthGrid>');
fprintf(f,'%s\n',['<EthetaMag>',num2str(1:15),'</EthetaMag>']);
fprintf(f,'%s\n','</arrayant></qdant>');
fclose(f);

ant = struct;
ant.azimuth_grid    = [-1.5,0,1.5,2] * pi/2;
ant.elevation_grid  = [-0.9,0,0.9] * pi/2;
ant.e_theta         = complex(reshape(1:12,3,[])/2, -reshape(1:12,3,[])*0.002);
ant.e_phi           = complex(-reshape(1:12,3,[]), -reshape(1:12,3,[])*0.001);
ant.element_pos     = [1;2;4];
ant.port_weights    = complex(1, 0.1);
ant.center_freq     = 2e9;
ant.name            = 'name';

id_file = quadriga_lib.qdant_write( 'testm.qdant', ant );

assertEqual( id_file, uint32(2) );

[r, layout] = quadriga_lib.qdant_read('testm.qdant',2);
A = real(r.e_theta); B = imag(r.e_theta); C = real(r.e_phi); D = imag(r.e_phi); E = r.azimuth_grid; F = r.elevation_grid;
G = r.element_pos; H = real(r.port_weights); I = imag(r.port_weights); J = r.center_freq; nameI = r.name;

assertElementsAlmostEqual( A, real(ant.e_theta), 'absolute', 1e-4 );
assertElementsAlmostEqual( B, imag(ant.e_theta), 'absolute', 1e-4 );
assertElementsAlmostEqual( C, real(ant.e_phi), 'absolute', 1e-4 );
assertElementsAlmostEqual( D, imag(ant.e_phi), 'absolute', 1e-4 );
assertElementsAlmostEqual( E, ant.azimuth_grid, 'absolute', 1e-6 );
assertElementsAlmostEqual( F, ant.elevation_grid, 'absolute', 1e-6 );
assertElementsAlmostEqual( G, ant.element_pos, 'absolute', 1e-4 );
assertElementsAlmostEqual( H, real(ant.port_weights), 'absolute', 1e-4 );
assertElementsAlmostEqual( I, imag(ant.port_weights), 'absolute', 1e-4 );
assertElementsAlmostEqual( J, ant.center_freq, 'absolute', 1e-4 );
assertTrue( strcmp(nameI,ant.name) );
assertEqual(layout, uint32([1,2]));

r = quadriga_lib.qdant_read('testm.qdant',1);
assertTrue( strcmp(r.name,'bla') );

id_file = quadriga_lib.qdant_write('testm.qdant', ant, 112);

assertEqual( id_file, uint32(112) );

% Without output argument, the ID goes to ans
quadriga_lib.qdant_write('testm.qdant', ant, 113);
assertTrue( exist('ans', 'var') == 1 );
assertEqual( ans, uint32(113) );

layout = uint32([1,2,112 ; 112, 112, 6]);

% Try setting a layout that contains an ID that is not in the file
try
    id_file = quadriga_lib.qdant_write('testm.qdant', ant, 5, layout);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Input ''layout'' contains an ID that is not in the file.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

quadriga_lib.qdant_write('testm.qdant', ant, 6, layout);

% Check if the layout can be restored (the entries are no frequency set, so read one entry by its id)
[~, layoutI] = quadriga_lib.qdant_read('testm.qdant', 1);
assertEqual(layout,layoutI);

% Test error: multiple outputs
try
    [~, ~] = quadriga_lib.qdant_write('testm.qdant', ant, 999);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Test error: a multi-frequency arrayant cannot be written to an existing file
try
    quadriga_lib.qdant_write('testm.qdant', [ant, ant]);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Cannot write a multi-frequency arrayant to the existing file ''testm.qdant''.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Test error: missing fields in the arrayant struct
ant = struct;
ant.azimuth_grid    = [-1.5,0,1.5,2] * pi/2;
ant.elevation_grid  = [-0.9,0,0.9] * pi/2;
ant.e_theta         = complex(reshape(1:12,3,[])/2, -reshape(1:12,3,[])*0.002);
try
    quadriga_lib.qdant_write('testm.qdant', ant);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Field ''e_phi'' not found in ''arrayant'' at index 1.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

try % Split mode (the arrayant fields as separate inputs) is not supported
    quadriga_lib.qdant_write('testm.qdant', [],[],[], e_theta_re, e_theta_im, e_phi_re, e_phi_im);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of input arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Test error: elevation_grid mismatch
try
    id_file = quadriga_lib.qdant_write('testm.qdant', mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
        azimuth_grid, elevation_grid(1:end-1)) );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Number of elements in ''elevation_grid'' does not match number of rows in pattern data.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Test error: azimuth_grid mismatch
try
    quadriga_lib.qdant_write('testm.qdant', mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, ...
        azimuth_grid(1:end-1), elevation_grid) );
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Number of elements in ''azimuth_grid'' does not match number of columns in pattern data.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Test error: pattern mismatch
try
    ant_bad = mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, azimuth_grid, elevation_grid );
    ant_bad.e_phi = ant_bad.e_phi(:,:,[1 1]);
    quadriga_lib.qdant_write('testm.qdant', ant_bad);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Sizes of ''e_theta'' and ''e_phi'' do not match.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

ant_s = mk_ant( e_theta_re, e_theta_im, e_phi_re, e_phi_im, azimuth_grid, elevation_grid );
ant_s.e_theta = single(ant_s.e_theta);
quadriga_lib.qdant_write('testm.qdant', ant_s);

%% Multi-frequency write & read-back
if exist('testm.qdant','file'), delete('testm.qdant'); end

% Build a 3-element struct array with distinct content per entry
base = struct;
base.azimuth_grid   = [-1.5,0,1.5,2] * pi/2;
base.elevation_grid = [-0.9,0,0.9] * pi/2;
base.e_theta        = complex(reshape(1:12,3,[])/2, -reshape(1:12,3,[])*0.002);
base.e_phi          = complex(-reshape(1:12,3,[]), -reshape(1:12,3,[])*0.001);
base.element_pos    = [1;2;4];
base.port_weights   = complex(1, 0.1);
base.center_freq    = 0;      % placeholder, overwritten per entry
base.name           = '';     % placeholder, overwritten per entry

ant3(1) = base; ant3(1).center_freq = 1e9; ant3(1).name = 'f1';
ant3(2) = base; ant3(2).center_freq = 2e9; ant3(2).name = 'f2';
ant3(2).e_theta = 2 * base.e_theta;
ant3(3) = base; ant3(3).center_freq = 3e9; ant3(3).name = 'f3';
ant3(3).e_theta = 3 * base.e_theta;

quadriga_lib.qdant_write('testm.qdant', ant3);   % void call, no id requested

% Read back as struct array, no id
[ant_read, layout] = quadriga_lib.qdant_read('testm.qdant');
assertEqual(numel(ant_read), 3);
assertEqual(layout, uint32([1;2;3]));            % [n_entries, 1] per the vector form of qdant_write

for k = 1:3
    assertTrue(strcmp(ant_read(k).name, ant3(k).name));
    assertElementsAlmostEqual(ant_read(k).center_freq, ant3(k).center_freq, 'absolute', 1e-4);
    assertElementsAlmostEqual(real(ant_read(k).e_theta),  real(ant3(k).e_theta),  'absolute', 1e-4);
end

% Pick one entry by id from the multi-freq file
ant_pick = quadriga_lib.qdant_read('testm.qdant', 2);
assertTrue(isstruct(ant_pick) && numel(ant_pick) == 1);
assertTrue(strcmp(ant_pick.name, 'f2'));
assertElementsAlmostEqual(ant_pick.center_freq, 2e9, 'absolute', 1e-4);

% Error: id not allowed for multi-element struct
try
    quadriga_lib.qdant_write('testm.qdant', ant3, 5);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = '''id'' and ''layout'' are not allowed for multi-frequency arrays';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Error: layout not allowed for multi-element struct
try
    quadriga_lib.qdant_write('testm.qdant', ant3, 0, uint32([1;2;3]));
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = '''id'' and ''layout'' are not allowed for multi-frequency arrays';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

delete('testm.qdant');

%% Errors name the entry of a struct array 1-based (C++ counts from 0)
a = quadriga_lib.generate_antenna('omni');
b = a; b.e_theta = b.e_theta(1:end-1, :); % third entry is invalid
assert_throws( @() quadriga_lib.qdant_write('testm.qdant', [a, a, b]), 'Entry 3: ' );
assert_throws( @() quadriga_lib.interpolate_pattern([a, a, b], 0, 0), ': Entry 3: ' ); % inside a C++ exception message

%% An empty center_freq field writes the default 299792458
ant = quadriga_lib.generate_antenna('omni');
quadriga_lib.qdant_write('testm.qdant', mk_ant( real(ant.e_theta), imag(ant.e_theta), real(ant.e_phi), imag(ant.e_phi), ...
    ant.azimuth_grid, ant.elevation_grid, [], [], [], [], 'x') );
a2 = quadriga_lib.qdant_read('testm.qdant', 1);
assertElementsAlmostEqual(a2.center_freq, 299792458, 'relative', 1.2e-7); % single precision
delete('testm.qdant');

%% IDs above 2^31 - 1 are written and read back
ant = quadriga_lib.generate_antenna('omni');
ant.name = 'big';
assertEqual( quadriga_lib.qdant_write('testm.qdant', ant, 3e9), uint32(3e9) );
a2 = quadriga_lib.qdant_read('testm.qdant', 3e9);
assertEqual( a2.name, 'big' );
delete('testm.qdant');

end

% Assert that fn() raises an error whose message contains expected (substring).
function assert_throws(fn, expected)
try
    fn();
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expected)) %#ok<STREMP>
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expected, '", GOT: "', ME.message, '"']);
    end
end
end

% Arrayant struct from the fields; omitted trailing fields are left out of the struct
function ant = mk_ant(e_theta_re, e_theta_im, e_phi_re, e_phi_im, azimuth_grid, elevation_grid, varargin)
ant = struct('e_theta', complex(e_theta_re, e_theta_im), 'e_phi', complex(e_phi_re, e_phi_im), ...
    'azimuth_grid', azimuth_grid, 'elevation_grid', elevation_grid);
names = {'element_pos', 'port_weights_re', 'port_weights_im', 'center_freq', 'name'};
for k = 1:numel(varargin)
    if k == 3
        ant.port_weights = complex(varargin{2}, varargin{3});
    elseif k ~= 2
        ant.(strrep(names{k}, 'port_weights_re', 'port_weights')) = varargin{k};
    end
end
end
