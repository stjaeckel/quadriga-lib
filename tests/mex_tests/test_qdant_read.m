% SPDX-License-Identifier: Apache-2.0
% Copyright (C) 2022-2026 Stephan Jaeckel (https://quadriga-lib.org)
% Part of quadriga-lib — see LICENSE for terms.

function test_qdant_read
% MEX interface test for quadriga_lib.qdant_read.
% Physics validation lives in the Catch2 suite (test_qdant_read.cpp).

%% Minimal file: one arrayant, defaults for the missing fields
f = fopen( 'test.qdant','w' );
fprintf(f,'%s\n','<qdant><arrayant>');
fprintf(f,'%s\n','<name>bla</name>');
fprintf(f,'%s\n','<ElevationGrid>-90 -45 0 45 90</ElevationGrid>');
fprintf(f,'%s\n','<AzimuthGrid>-180 0 90</AzimuthGrid>');
fprintf(f,'%s\n',['<EthetaMag>',num2str(1:15),'</EthetaMag>']);
fprintf(f,'%s\n','</arrayant></qdant>');
fclose(f);

[ant, layout] = quadriga_lib.qdant_read('test.qdant');
e_theta_re = real(ant.e_theta); e_theta_im = imag(ant.e_theta); e_phi_re = real(ant.e_phi); e_phi_im = imag(ant.e_phi);
azimuth_grid = ant.azimuth_grid; elevation_grid = ant.elevation_grid; element_pos = ant.element_pos;
port_weights_re = real(ant.port_weights); port_weights_im = imag(ant.port_weights); center_freq = ant.center_freq; name = ant.name;

assertTrue( isa(e_theta_re,'double') );
assertTrue( isa(e_theta_im,'double') );
assertTrue( isa(e_phi_re,'double') );
assertTrue( isa(e_phi_im,'double') );
assertTrue( isa(azimuth_grid,'double') );
assertTrue( isa(elevation_grid,'double') );
assertTrue( isa(element_pos,'double') );
assertTrue( isa(port_weights_re,'double') );
assertTrue( isa(port_weights_im,'double') );
assertTrue( isa(center_freq,'double') );
assertTrue( isa(layout,'uint32') );

assertElementsAlmostEqual( 20*log10(e_theta_re), reshape(1:15,3,5)', 'absolute', 1e-14 );
assertElementsAlmostEqual( e_theta_im, zeros(5,3), 'absolute', 1e-14 );
assertElementsAlmostEqual( e_phi_re, zeros(5,3), 'absolute', 1e-14 );
assertElementsAlmostEqual( e_phi_im, zeros(5,3), 'absolute', 1e-14 );
assertElementsAlmostEqual( azimuth_grid, [-pi,0,pi/2], 'absolute', 1e-13 );
assertElementsAlmostEqual( elevation_grid, [-pi/2,-pi/4,0,pi/4,pi/2], 'absolute', 1e-13 );
assertElementsAlmostEqual( element_pos, [0;0;0], 'absolute', 1e-13 );
assertElementsAlmostEqual( port_weights_re, 1, 'absolute', 1e-13 );
assertElementsAlmostEqual( port_weights_im, 0, 'absolute', 1e-13 );
assertElementsAlmostEqual( center_freq, 299792458, 'absolute', 1e-13 );
assertTrue( strcmp(name,'bla') );
assertEqual( layout, uint32(1) );

ant_scalar = quadriga_lib.qdant_read('test.qdant');
assertTrue(isstruct(ant_scalar) && numel(ant_scalar) == 1);
assertTrue(strcmp(ant_scalar.name, 'bla'));

%% Namespaced tags, layout and all fields
f = fopen( 'test.qdant','w' );
fprintf(f,'%s\n','<?xml version="1.0" encoding="UTF-8"?><qdant xmlns:xx="test">');
fprintf(f,'%s\n','<xx:layout>1,1 1,1 1,1</xx:layout>');
fprintf(f,'%s\n','<xx:arrayant id="1">');
fprintf(f,'%s\n','<xx:AzimuthGrid>-90 -45 0 45 90</xx:AzimuthGrid>');
fprintf(f,'%s\n','<xx:ElevationGrid>-90 0 90</xx:ElevationGrid>');
fprintf(f,'%s\n',['<xx:EphiMag>',num2str(zeros(1,15)),'</xx:EphiMag>']);
fprintf(f,'%s\n',['<xx:EphiPhase>',num2str(ones(1,15)*90),'</xx:EphiPhase>']);
fprintf(f,'%s\n',['<xx:EthetaMag>',num2str(ones(1,15)*3),'</xx:EthetaMag>']);
fprintf(f,'%s\n',['<xx:EthetaPhase>',num2str(ones(1,15)*-90),'</xx:EthetaPhase>']);
fprintf(f,'%s\n','<xx:ElementPosition>1,2,3</xx:ElementPosition>');
fprintf(f,'%s\n','<xx:CouplingAbs>1</xx:CouplingAbs>');
fprintf(f,'%s\n','<xx:CouplingPhase>45</xx:CouplingPhase>');
fprintf(f,'%s\n','<xx:CenterFrequency>3e9</xx:CenterFrequency>');
fprintf(f,'%s\n','</xx:arrayant></qdant>');
fclose(f);

[ant, layout] = quadriga_lib.qdant_read('test.qdant',1);
e_theta_re = real(ant.e_theta); e_theta_im = imag(ant.e_theta); e_phi_re = real(ant.e_phi); e_phi_im = imag(ant.e_phi);
azimuth_grid = ant.azimuth_grid; elevation_grid = ant.elevation_grid; element_pos = ant.element_pos;
port_weights_re = real(ant.port_weights); port_weights_im = imag(ant.port_weights); center_freq = ant.center_freq; name = ant.name;

assertElementsAlmostEqual( azimuth_grid, [-pi/2,-pi/4,0,pi/4,pi/2], 'absolute', 1e-12 );
assertElementsAlmostEqual( elevation_grid, [-pi/2,0,pi/2], 'absolute', 1e-12 );
assertElementsAlmostEqual( e_theta_re, zeros(3,5), 'absolute', 1e-12 );
assertElementsAlmostEqual( e_theta_im, -sqrt(10^(0.3)*ones(3,5)), 'absolute', 1e-12 );
assertElementsAlmostEqual( e_phi_re, zeros(3,5), 'absolute', 1e-12 );
assertElementsAlmostEqual( e_phi_im, ones(3,5), 'absolute', 1e-12 );
assertElementsAlmostEqual( element_pos, [1;2;3], 'absolute', 1e-12 );
assertElementsAlmostEqual( port_weights_re, 1/sqrt(2), 'absolute', 1e-12 );
assertElementsAlmostEqual( port_weights_im, 1/sqrt(2), 'absolute', 1e-12 );
assertElementsAlmostEqual( center_freq, 3e9, 'absolute', 1e-12 );
assertTrue( strcmp(name,'unknown') );
assertEqual( layout, ones(2,3,'uint32') );

[data, layout] = quadriga_lib.qdant_read('test.qdant',1);
assertElementsAlmostEqual( real(data.e_theta), e_theta_re, 'absolute', 1e-14 );
assertElementsAlmostEqual( imag(data.e_theta), e_theta_im, 'absolute', 1e-14 );
assertElementsAlmostEqual( real(data.e_phi), e_phi_re, 'absolute', 1e-14)
assertElementsAlmostEqual( imag(data.e_phi), e_phi_im, 'absolute', 1e-14)
assertElementsAlmostEqual( data.azimuth_grid, azimuth_grid, 'absolute', 1e-14)
assertElementsAlmostEqual( data.elevation_grid, elevation_grid, 'absolute', 1e-14)
assertElementsAlmostEqual( data.element_pos, element_pos, 'absolute', 1e-14)
assertElementsAlmostEqual( real(data.port_weights), port_weights_re, 'absolute', 1e-14)
assertElementsAlmostEqual( imag(data.port_weights), port_weights_im, 'absolute', 1e-14)
assertElementsAlmostEqual( data.center_freq, center_freq, 'absolute', 1e-14)
assertTrue( strcmp(data.name,'unknown') );
assertEqual( layout, ones(2,3,'uint32') );

%% Two antenna arrays with uncommon formats
f = fopen( 'test.qdant','w' );
fprintf(f,'<qdant><arrayant id="1">\n');
fprintf(f,'<ElevationGrid> -45 45</ElevationGrid>\n');
fprintf(f,'<AzimuthGrid>-90 0 90</AzimuthGrid>\n');
fprintf(f,'<EthetaMag>\n\t1 1 1\n\t2 2 3\n</EthetaMag>\n');
fprintf(f,'</arrayant><arrayant id="3">\n');
fprintf(f,'<ElevationGrid> -45 45</ElevationGrid>');
fprintf(f,'<NoElements>2</NoElements>');
fprintf(f,'<AzimuthGrid>-90 0 90</AzimuthGrid>\n');
fprintf(f,'<EphiMag el="2">\n\t1 2 3\n\t-1 -2 -3\n</EphiMag>\n');
fprintf(f,'<EphiPhase el="2">90 90 90 -90 -90 -90</EphiPhase>\n');
fprintf(f,'<CouplingAbs>1 2</CouplingAbs>\n');
fprintf(f,'<CouplingPhase>45 -90</CouplingPhase>\n');
fprintf(f,'<name>xxx</name>\n');
fprintf(f,'</arrayant></qdant>\n');
fclose(f);

[data, layout] = quadriga_lib.qdant_read('test.qdant',1);

assertEqual( layout, uint32([1 3]) );

assertElementsAlmostEqual( real(data.e_theta), sqrt([1.26 1.26 1.26 ; 1.58 1.58 2]), 'absolute', 1e-2 );

data = quadriga_lib.qdant_read('test.qdant',3);

assertElementsAlmostEqual( real(data.e_theta), zeros(2,3,2), 'absolute', 1e-13 );
assertElementsAlmostEqual( real(data.e_phi), zeros(2,3,2), 'absolute', 1e-13 );
assertElementsAlmostEqual( imag(data.e_phi(:,:,2)), [1;-1].*sqrt(10.^([1 2 3 ; -1 -2 -3]/10)), 'absolute', 1e-13 );
assertElementsAlmostEqual( real(data.port_weights), [1/sqrt(2);0], 'absolute', 1e-13 );
assertElementsAlmostEqual( imag(data.port_weights), [1/sqrt(2);-2], 'absolute', 1e-13 );
assertTrue( strcmp(data.name,'xxx') );

% Read all entries (no id): the two entries differ in the number of elements, so they are no frequency set
for id_arg = {{}, {[]}}   % [] as id behaves like omitting it
    failed = false;
    try
        [~] = quadriga_lib.qdant_read('test.qdant', id_arg{1}{:});
    catch ME
        failed = ~isempty(strfind(ME.message, 'do not form a frequency set'));
    end
    assertTrue(failed);
end

% Error: separate field outputs (split mode) are not supported
try
    [~,~,~] = quadriga_lib.qdant_read('test.qdant', 1);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

%% Errors
try
    [~,~,~] = quadriga_lib.qdant_read('test.qdant',3);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Wrong number of output arguments.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% AzimuthGrid missing
f = fopen( 'test.qdant','w' );
fprintf(f,'<qdant><arrayant>\n');
fprintf(f,'<ElevationGrid>-90 -45 0 45 90</ElevationGrid>\n');
fprintf(f,'</arrayant></qdant>');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant');
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Antenna array object must have an ''azimuth_grid''.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% AzimuthGrid tag not closed correctly
f = fopen( 'test.qdant','w' );
fprintf(f,'<qdant><arrayant>\n');
fprintf(f,'<ElevationGrid>-90 -45 0 45 90</ElevationGrid>\n');
fprintf(f,'<AzimuthGrid>-90 0 90</AzimuthGridXXX>\n');
fprintf(f,'</arrayant></qdant>');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant',1);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Start-end tags mismatch';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Wrong number of entries in EthetaMag
f = fopen( 'test.qdant','w' );
fprintf(f,'<qdant><arrayant>\n');
fprintf(f,'<ElevationGrid>-90 -45 0 45 90</ElevationGrid>\n');
fprintf(f,'<AzimuthGrid>-90 0 90</AzimuthGrid>\n');
fprintf(f,'%s\n',['<EthetaMag>',num2str(1:16),'</EthetaMag>']);
fprintf(f,'</arrayant></qdant>');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant');
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Number of entries in antenna field pattern does not match the number of azimuth * elevation angles.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Wrong number of entries in CouplingAbs
f = fopen( 'test.qdant','w' );
fprintf(f,'<qdant><arrayant><NoElements>2</NoElements>\n');
fprintf(f,'<ElevationGrid>-90 -45 0 45 90</ElevationGrid>\n');
fprintf(f,'<AzimuthGrid>-90 0 90</AzimuthGrid>\n');
fprintf(f,'%s\n',['<EthetaMag>',num2str(1:15),'</EthetaMag>']);
fprintf(f,'<CouplingAbs>1 2 3</CouplingAbs>\n');
fprintf(f,'</arrayant></qdant>');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant');
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = '''port_weights_abs'' must be a matrix with number of rows equal to number of elements';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% CouplingPhase with multiple ports without CouplingAbs
f = fopen( 'test.qdant','w' );
fprintf(f,'<qdant><arrayant>\n');
fprintf(f,'<ElevationGrid>-90 -45 0 45 90</ElevationGrid>\n');
fprintf(f,'<AzimuthGrid>-90 0 90</AzimuthGrid>\n');
fprintf(f,'<CouplingPhase>90 90</CouplingPhase>\n');
fprintf(f,'</arrayant></qdant>');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant');
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'Number of entries in ''port_weights_phase'' must match number of entries in ''port_weights_abs''.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Not a XML File
f = fopen( 'test.qdant','w' );
fprintf(f,'bla bla bla\n');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant',1);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'No document element found';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

% Not a QDANT file (KML instead)
f = fopen( 'test.qdant','w' );
fprintf(f,'<?xml version="1.0" encoding="UTF-8"?>\n');
fprintf(f,'<kml xmlns="http://www.opengis.net/kml/2.2">\n');
fprintf(f,'  <Placemark>\n');
fprintf(f,'    <name>A simple placemark on the ground</name>\n');
fprintf(f,'    <Point>\n');
fprintf(f,'		<coordinates>8.542952335953721,47.36685263064198,0</coordinates>\n');
fprintf(f,'    </Point>\n');
fprintf(f,'  </Placemark>\n');
fprintf(f,'</kml>\n');
fclose(f);

try
    [~] = quadriga_lib.qdant_read('test.qdant',1);
    error('moxunit:exceptionNotRaised', 'Expected an error!');
catch ME
    expectedErrorMessage = 'File format is invalid. Requires ''QuaDRiGa Array Antenna Exchange Format (QDANT)''.';
    if strcmp(ME.identifier, 'moxunit:exceptionNotRaised') || isempty(strfind(ME.message, expectedErrorMessage))
        error('moxunit:exceptionNotRaised', ['EXPECTED: "', expectedErrorMessage, '", GOT: "',ME.message,'"']);
    end
end

delete('test.qdant');

% Without 'ids', all entries are read; they must form a frequency set (same element count and grids)
fn = [tempname, '.qdant'];
a1 = quadriga_lib.generate_antenna('omni');
a2 = a1; a2.center_freq = 2e9; a2.e_theta = 0.5 * a2.e_theta;
quadriga_lib.qdant_write(fn, a1, 1);
quadriga_lib.qdant_write(fn, a2, 2);
r = quadriga_lib.qdant_read(fn);
assertEqual( size(r), [1 2] );
assertElementsAlmostEqual( [r.center_freq], [a1.center_freq, 2e9], 'relative', 1.2e-7 ); % single precision
delete(fn);

quadriga_lib.qdant_write(fn, quadriga_lib.generate_antenna('omni'), 1);   % 1 element
quadriga_lib.qdant_write(fn, quadriga_lib.generate_antenna('xpol'), 2);   % 2 elements
failed = false;
try
    [~] = quadriga_lib.qdant_read(fn);
catch ME
    failed = ~isempty(strfind(ME.message, fn)) && ~isempty(strfind(ME.message, 'frequency set')) && ...
        ~isempty(strfind(ME.message, '''ids'''));
end
assertTrue( failed );
r1 = quadriga_lib.qdant_read(fn, 1);   % single entries can still be read by ID
r2 = quadriga_lib.qdant_read(fn, 2);
assertEqual( size(real(r1.e_theta), 3), 1 );
assertEqual( size(real(r2.e_theta), 3), 2 );
delete(fn);

quadriga_lib.qdant_write(fn, quadriga_lib.generate_antenna('omni'), 1);      % 10 deg grid
quadriga_lib.qdant_write(fn, quadriga_lib.generate_antenna('omni', 5), 2);   % 5 deg grid
failed = false;
try
    [~] = quadriga_lib.qdant_read(fn);
catch ME
    failed = ~isempty(strfind(ME.message, 'frequency set'));
end
assertTrue( failed );
delete(fn);


% A vector of IDs gives a struct array in the given order, duplicates included; an ID that is 0 or not in the file is an error
fn = [tempname, '.qdant'];
for n = 1:3
    a = quadriga_lib.generate_antenna('omni');
    a.center_freq = n * 1e9;
    quadriga_lib.qdant_write(fn, a, n);
end
r = quadriga_lib.qdant_read(fn, [3 1 3]);
assertEqual( size(r), [1 3] );
assertEqual( [r.center_freq], [3e9, 1e9, 3e9] );
r = quadriga_lib.qdant_read(fn, 2);
assertEqual( r.center_freq, 2e9 );
for bad_id = {0, 4, [1 4], [1 0]}
    failed = false;
    try
        [~] = quadriga_lib.qdant_read(fn, bad_id{1});
    catch ME
        failed = ~isempty(regexpi(ME.message, '\<ids?\>', 'once'));
    end
    assertTrue( failed );
end
assertEqual( numel(quadriga_lib.qdant_read(fn, [])), numel(quadriga_lib.qdant_read(fn)) );
delete(fn);

% 0 to 2 outputs work, 0 behaves as 1; more outputs are an error
fn = [tempname, '.qdant'];
a1 = quadriga_lib.generate_antenna('xpol');
quadriga_lib.qdant_write(fn, a1, 1);
ref = quadriga_lib.qdant_read(fn, 1);
quadriga_lib.qdant_read(fn, 1);
assertEqual( ans, ref );
[out1, out2] = quadriga_lib.qdant_read(fn, 1);
assertEqual( out1, ref );
assertEqual( out2, uint32(1) );

% Multi-entry file without 'ids': 0 outputs behave as 1
a2 = a1; a2.center_freq = 2e9;
quadriga_lib.qdant_write(fn, a2, 2);
r = quadriga_lib.qdant_read(fn);
quadriga_lib.qdant_read(fn);
assertEqual( ans, r );
assertEqual( size(ans), [1 2] );
failed = false;
try
    [~, ~, ~] = quadriga_lib.qdant_read(fn);
catch ME
    failed = ~isempty(strfind(ME.message, 'Wrong number of output arguments.'));
end
assertTrue( failed );
delete(fn);
end
